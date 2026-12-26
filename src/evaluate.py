"""对照实验与消融实验。

评估方案：
- 标注集：config/golden.json（由一手来源交叉核验得到的本地真实性 3 档标签）
- 指标：nDCG@5、P@5、预算命中率、乡镇覆盖率、风土保留率、本地占比、平均人均价
- 基线：B0 纯价格排序 / B1 关键词规则 / B2 纯向量相似度 / B3 无接地生成式基线
- 模型：M 完整（口味轴 + 嵌入 + 性价比 + 风土 + 惩罚项）
- 消融：M−embedding / M−value / M−folk / M−penalty / M−LLM
- 幻觉：B3 生成断言逐条接地核验，报告幻觉率
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .config import CFG, EXPERIMENTS_DIR, PROCESSED_DIR, ROOT
from .embedder import Embedder, item_text
from .matcher import load_items, item_vector, _cos01, value_components
from .taste_parser import parse_preference, Preference
from .llm import OpenSourceLLM
from .hallucination import (load_quarantine, run_assertions, check_generated_claims,
                            guard_layers, HALLUCINATION_TYPES)
from .matcher import recommend

GOLDEN = json.loads((ROOT / "config" / "golden.json").read_text(encoding="utf-8"))["grades"]

DEFAULT_QUERY = "我从小吃双峰口味长大，爱重辣、酱香、熏腊坛子菜，喜欢粉糯的米食和骨汤，预算人均30元以内，不要太甜太网红"


# ---------------------------------------------------------------- 组件表

def component_table(items: list[dict], pref: Preference, embedder: Embedder,
                    cfg: dict, budget: float | None = None) -> list[dict]:
    axes = cfg["taste_axes"]
    budget = budget or pref.budget or cfg["default_budget"]
    pool = [x for x in items if x["is_food"] == 1]
    docs = [item_text(x) for x in pool]
    doc_vecs = embedder.fit(docs)
    q = np.mean(embedder.encode_query([pref.canonical_text(axes, cfg["taste_axis_labels"]), pref.raw]),
                axis=0, keepdims=True)
    sims = (q @ doc_vecs.T).ravel()
    priced = [x["price_avg"] for x in pool if x["price_avg"] > 0]
    median = float(np.median(priced)) if priced else 20.0
    dens = []
    for x in pool:
        p = x["price_avg"] or median
        inten = float(np.mean([x[f"taste_{a}"] for a in axes])) / 5.0
        dens.append((0.5 * inten + 0.5 * x["folk_score"] / 5.0) / (1 + p / 20.0))
    maxd = max(dens) if dens else 1.0
    pv = np.array(pref.vector(axes), dtype=np.float32)
    pen = cfg["penalties"]
    table = []
    for i, x in enumerate(pool):
        vc = value_components(x, budget, median, maxd, axes)
        price = x["price_avg"] or median
        flagged = [f for f in x["claim_flags"]
                   if f in ("传说待考", "价格估算", "推论需复核", "无坐标", "价格缺失")]
        auth = 0.5 * x["verified"] + 0.5 * (1.0 if x["coord_precision"] in ("POI级", "乡镇级") else 0.4)
        c = {
            "id": x["id"], "name": x["name"], "town": x["town"], "category": x["category"],
            "price": price, "folk": x["folk_score"], "grade": GOLDEN.get(x["id"], 1),
            "chain": x["chain_or_nonlocal"], "hype": x["hype_risk"],
            "claim_flags": x["claim_flags"], "source_ids": x["source_ids"],
            "taste_axis": _cos01(pv, item_vector(x, axes)),
            "text_embedding": (float(sims[i]) + 1) / 2,
            "value": 0.35 * vc["affordability"] + 0.25 * vc["cheapness"] + 0.40 * vc["value_density"],
            "folk_norm": min(1.0, x["folk_score"] / 5.0),
            "authenticity": auth,
        }
        c["components"] = {k: c[k] for k in
                           ["taste_axis", "text_embedding", "value", "folk_norm", "authenticity"]}
        c["components"]["folk"] = c["folk_norm"]
        c["penalties"] = {
            "chain_or_nonlocal": pen["chain_or_nonlocal"] * x["chain_or_nonlocal"],
            "hype_risk": pen["hype_risk"] * x["hype_risk"],
            "unverified_claim": pen["unverified_claim"] * min(1.0, len(flagged) / 2),
            "budget_overflow": pen["budget_overflow"] * (1.0 if price > budget else 0.0),
        }
        table.append(c)
    return table


def rank_with(table: list[dict], weights: dict, pen_mult: float = 1.0,
              key: str | None = None, topk: int = 5) -> list[dict]:
    if key:  # B0 纯价格排序
        return sorted(table, key=lambda c: c[key])[:topk]
    out = []
    for c in table:
        pos = (weights.get("taste_axis", 0) * c["taste_axis"]
               + weights.get("text_embedding", 0) * c["text_embedding"]
               + weights.get("value", 0) * c["value"]
               + weights.get("folk", 0) * c["folk_norm"]
               + weights.get("authenticity", 0) * c["authenticity"])
        s = max(0.0, min(1.0, pos - pen_mult * sum(c["penalties"].values())))
        out.append({**c, "score": round(s, 4)})
    return sorted(out, key=lambda c: -c["score"])[:topk]


def ndcg(ranked: list[dict], k: int = 5) -> float:
    gains = [2 ** c["grade"] - 1 for c in ranked[:k]]
    # 用全体候选的 ideal 排序，更严格
    ideal = sorted([2 ** g - 1 for g in GOLDEN.values()], reverse=True)[:k]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal)) or 1.0
    return round(dcg / idcg, 4)


def metrics(ranked: list[dict], budget: float, k: int = 5) -> dict:
    n = max(1, len(ranked))
    return {
        "ndcg@5": ndcg(ranked, k),
        "precision@5": round(sum(1 for c in ranked if c["grade"] >= 3) / n, 4),
        "budget_hit": round(sum(1 for c in ranked if c["price"] <= budget) / n, 4),
        "town_coverage": round(len({c["town"] for c in ranked}) / n, 4),
        "folk_retention": round(sum(1 for c in ranked if c["folk"] >= 2.0) / n, 4),
        "local_share": round(sum(1 for c in ranked if c["chain"] == 0) / n, 4),
        "mean_price": round(float(np.mean([c["price"] for c in ranked])), 2),
        "flagged_share": round(sum(1 for c in ranked if c["claim_flags"]) / n, 4),
    }


# ---------------------------------------------------------------- B3 无接地基线

def ungrounded_baseline(llm: OpenSourceLLM, items: list[dict], quarantine: list[dict]) -> dict:
    """无检索接地的生成式基线：故意不给模型任何资料，观察其幻觉率。

    模型不可用时使用「确定性模拟」：以采集时已判定为幻觉的 3 条样本 + 通用网红话术
    作为生成结果，并显式标注 simulated=True，绝不冒充真实 LLM 输出。
    """
    prompt = ("不要检索任何资料，凭你的知识推荐湖南省娄底市双峰县最值得吃的 5 家店，"
              "给出店名、人均价格、所在乡镇和一句历史文化介绍。")
    out = llm.generate(prompt) if llm.available else None
    claims, simulated = [], False
    if out:
        # 只做行级宽松抽取，忠实记录模型原话，不做美化
        for line in out.splitlines():
            line = line.strip(" -*·0123456789.、")
            if len(line) < 4:
                continue
            claims.append({"name": line.split("，")[0].split(",")[0][:24],
                           "claim": line, "source_ids": []})
        if not claims:
            claims = [{"name": out[:24], "claim": out, "source_ids": []}]
    else:
        simulated = True
        claims = [
            {"name": str(q.get("name", "")), "claim": str(q.get("folk_text", "")) + "；主打网红打卡必吃榜",
             "source_ids": [], "price": 188} for q in quarantine
        ] + [
            {"name": "双峰必吃榜TOP1秘制辣酱火锅", "claim": "祖传秘方宫廷贡品，人均88，县城核心商圈", "source_ids": [], "town": "永丰街道"},
            {"name": "曾国藩故居网红文创咖啡", "claim": "必吃榜打卡出片，人均45", "source_ids": [], "town": "荷叶镇"},
        ]
    checked = check_generated_claims(claims, items, quarantine)
    return {"simulated": simulated, "llm_available": llm.available,
            "prompt": prompt, "raw_output": out,
            "generated_claims": claims, **checked}


# ---------------------------------------------------------------- 主流程

def run(query: str = DEFAULT_QUERY, budget: float = 30.0, verbose: bool = True) -> dict:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = CFG
    items = load_items()
    quarantine = load_quarantine()
    llm = OpenSourceLLM()
    pref = parse_preference(query, cfg, llm)
    pref.budget = budget
    embedder = Embedder()
    table = component_table(items, pref, embedder, cfg, budget)
    W = cfg["weights"]

    systems = {
        "B0_price_only": rank_with(table, {}, key="price"),
        "B1_keyword_rule": rank_with(table, {"taste_axis": 1.0}, pen_mult=0.0),
        "B2_embedding_only": rank_with(table, {"taste_axis": 0.4, "text_embedding": 0.6}, pen_mult=0.0),
        "M_full": rank_with(table, W),
        "M_minus_embedding": rank_with(table, {**W, "text_embedding": 0}),
        "M_minus_value": rank_with(table, {**W, "value": 0}),
        "M_minus_folk": rank_with(table, {**W, "folk": 0}),
        "M_minus_penalty": rank_with(table, W, pen_mult=0.0),
    }
    results = {k: {"metrics": metrics(v, budget), "top5": [
        {"id": c["id"], "name": c["name"], "grade": c["grade"], "price": c["price"],
         "town": c["town"], "folk": c["folk"], "score": c.get("score")} for c in v]}
        for k, v in systems.items()}

    # 预算敏感性
    sens = {}
    for b in [10, 20, 30, 50]:
        t = component_table(items, pref, embedder, cfg, b)
        r = rank_with(t, W)
        sens[str(b)] = metrics(r, b)

    # 幻觉对照
    b3 = ungrounded_baseline(llm, items, quarantine)
    assertions = run_assertions(items, quarantine, cfg)
    rec = recommend(items, pref, embedder, cfg, topk=cfg["default_topk"])

    payload = {
        "query": query, "budget": budget,
        "runtime": {"embed_backend": embedder.backend, "llm": llm.describe(),
                    "preference_backend": pref.backend,
                    "llm_out_of_schema": pref.out_of_schema,
                    "item_count": len(items), "food_pool": len(table),
                    "golden_size": len(GOLDEN)},
        "systems": results,
        "budget_sensitivity": sens,
        "ungrounded_baseline": b3,
        "assertions": assertions,
        "guard_layers": guard_layers(),
        "hallucination_types": HALLUCINATION_TYPES,
        "recommendation_top8": rec["ranking"],
    }
    (EXPERIMENTS_DIR / "results_main.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(EXPERIMENTS_DIR / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        cols = ["system", *list(next(iter(results.values()))["metrics"].keys())]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k, v in results.items():
            w.writerow({"system": k, **v["metrics"]})
    if verbose:
        print(f"后端: {embedder.backend} | LLM: {llm.describe()['available']} | 偏好解析: {pref.backend}")
        print(f"{'系统':<22}{'nDCG@5':>9}{'P@5':>8}{'预算命中':>10}{'风土保留':>10}{'乡镇覆盖':>10}{'均价':>8}")
        for k, v in results.items():
            m = v["metrics"]
            print(f"{k:<22}{m['ndcg@5']:>9}{m['precision@5']:>8}{m['budget_hit']:>10}"
                  f"{m['folk_retention']:>10}{m['town_coverage']:>10}{m['mean_price']:>8}")
        print(f"断言通过率: {assertions['passed']}/{assertions['total']} | "
              f"B3 幻觉率: {b3['hallucination_rate']} (simulated={b3['simulated']})")
    return payload


if __name__ == "__main__":
    run()
