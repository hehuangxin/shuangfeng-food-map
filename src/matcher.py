"""个性化口味匹配 + 高性价比打分 + 风土保留约束。

最终得分 = w1·口味轴匹配 + w2·嵌入语义匹配 + w3·性价比 + w4·风土加成 + w5·可核验性
           − 连锁/外来 − 网红化 − 未核验陈述 − 超预算

每一项都返回可解释的分项明细（breakdown），便于对照实验与人工复核。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .config import CFG, PROCESSED_DIR
from .embedder import Embedder, item_text
from .taste_parser import Preference

NUM_FIELDS = ["lat", "lng", "price_avg", "price_low", "price_high", "folk_score",
              "is_food", "chain_or_nonlocal", "hype_risk", "verified", "desensitized",
              *[f"taste_{a}" for a in CFG["taste_axes"]]]


def load_items(path: Path | None = None) -> list[dict]:
    with open(path or PROCESSED_DIR / "foods.csv", "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in NUM_FIELDS:
            v = r.get(k, "")
            r[k] = float(v) if v not in ("", None) else 0.0
        r["claim_flags"] = [x for x in r.get("claim_flags", "").split("|") if x]
        r["source_ids"] = [x for x in r.get("source_ids", "").split("|") if x]
    return rows


def item_vector(item: dict, axes: list[str]) -> np.ndarray:
    return np.array([item[f"taste_{a}"] for a in axes], dtype=np.float32)


def _cos01(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return max(0.0, float(np.dot(a, b) / (na * nb)))


def value_components(item: dict, budget: float, median_price: float,
                     max_density: float, axes: list[str]) -> dict:
    """性价比 = 预算可负担性 + 相对便宜度 + 单位价格的风味/风土密度。"""
    price = item["price_avg"] or median_price
    afford = max(0.0, min(1.0, 1.0 - max(0.0, price - budget) / max(budget, 1.0)))
    cheap = max(0.0, min(1.0, 1.0 - price / max(median_price * 3.0, 1.0)))
    intensity = float(np.mean([item[f"taste_{a}"] for a in axes])) / 5.0
    density = (0.5 * intensity + 0.5 * item["folk_score"] / 5.0) / (1.0 + price / 20.0)
    return {
        "affordability": afford,
        "cheapness": cheap,
        "value_density": max(0.0, min(1.0, density / max(max_density, 1e-6))),
    }


def score_item(item: dict, pref_vec: np.ndarray, text_sim: float, value: dict,
               cfg: dict, cfg_weights: dict | None = None) -> dict:
    axes = cfg["taste_axes"]
    w = dict(cfg_weights or cfg["weights"])
    pen = cfg["penalties"]
    budget = value["_budget"]
    price = item["price_avg"] or value["_median"]

    taste_sim = _cos01(pref_vec, item_vector(item, axes))
    folk = min(1.0, item["folk_score"] / 5.0)
    auth = 0.5 * item["verified"] + 0.5 * (1.0 if item["coord_precision"] in ("POI级", "乡镇级") else 0.4)
    vs = 0.35 * value["affordability"] + 0.25 * value["cheapness"] + 0.40 * value["value_density"]

    pos = {
        "taste_axis": w.get("taste_axis", 0) * taste_sim,
        "text_embedding": w.get("text_embedding", 0) * ((text_sim + 1) / 2),
        "value": w.get("value", 0) * vs,
        "folk": w.get("folk", 0) * folk,
        "authenticity": w.get("authenticity", 0) * auth,
    }
    flagged = [f for f in item["claim_flags"]
               if f in ("传说待考", "价格估算", "推论需复核", "无坐标", "价格缺失")]
    neg = {
        "chain_or_nonlocal": pen["chain_or_nonlocal"] * item["chain_or_nonlocal"],
        "hype_risk": pen["hype_risk"] * item["hype_risk"],
        "unverified_claim": pen["unverified_claim"] * min(1.0, len(flagged) / 2),
        "budget_overflow": pen["budget_overflow"] * (1.0 if price > budget else 0.0),
    }
    total = max(0.0, min(1.0, sum(pos.values()) - sum(neg.values())))
    return {
        "id": item["id"], "name": item["name"], "category": item["category"],
        "town": item["town"], "address": item["address"],
        "price": item["price_avg"], "price_basis": item["price_basis"],
        "folk_score": item["folk_score"], "coord_precision": item["coord_precision"],
        "claim_flags": item["claim_flags"], "source_ids": item["source_ids"],
        "score": round(total, 4),
        "taste_sim": round(taste_sim, 4), "text_sim": round(text_sim, 4),
        "value": round(vs, 4), "positive": {k: round(v, 4) for k, v in pos.items()},
        "penalty": {k: round(v, 4) for k, v in neg.items()},
        "why": build_explanation(item, pref_vec, axes, cfg["taste_axis_labels"]),
    }


def build_explanation(item: dict, pref_vec: np.ndarray, axes: list[str], labels: dict) -> str:
    contrib = [(a, pref_vec[i] * item[f"taste_{a}"]) for i, a in enumerate(axes)]
    top = sorted([c for c in contrib if c[1] > 0], key=lambda x: -x[1])[:3]
    conflict = sorted([c for c in contrib if c[1] < 0], key=lambda x: x[1])[:1]
    bits = []
    if top:
        bits.append("口味命中" + "、".join(labels[a] for a, _ in top))
    if conflict and conflict[0][1] < 0:
        bits.append(f"与偏好「{labels[conflict[0][0]]}」略冲突")
    if item["folk_score"] >= 2.5:
        bits.append("本地风土背景扎实")
    if item["price_avg"] and item["price_avg"] <= 15:
        bits.append(f"人均约{item['price_avg']:g}元、亲民")
    if item["chain_or_nonlocal"]:
        bits.append("外来风味，非本地口味主线")
    if item["hype_risk"] >= 0.3:
        bits.append("含网红化经营元素，已降权")
    return "；".join(bits) or "综合分一般"


def recommend(items: list[dict], pref: Preference, embedder: Embedder | None = None,
              cfg: dict | None = None, topk: int | None = None,
              weights: dict | None = None, only_food: bool = True) -> dict:
    """返回排序结果与完整运行元信息（后端、权重、向量、可解释明细）。"""
    cfg = cfg or CFG
    embedder = embedder or Embedder()
    axes = cfg["taste_axes"]
    budget = pref.budget or cfg["default_budget"]
    topk = topk or cfg["default_topk"]

    pool = [x for x in items if (x["is_food"] == 1 or not only_food)]
    docs = [item_text(x) for x in pool]
    doc_vecs = embedder.fit(docs)

    queries = [pref.canonical_text(axes, cfg["taste_axis_labels"]), pref.raw]
    q_vecs = embedder.encode_query(queries)
    q_vec = np.mean(q_vecs, axis=0, keepdims=True)
    text_sims = (q_vec @ doc_vecs.T).ravel()

    priced = [x["price_avg"] for x in pool if x["price_avg"] > 0]
    median_price = float(np.median(priced)) if priced else 20.0
    pref_vec = np.array(pref.vector(axes), dtype=np.float32)
    densities = []
    for x in pool:
        p = x["price_avg"] or median_price
        intensity = float(np.mean([x[f"taste_{a}"] for a in axes])) / 5.0
        densities.append((0.5 * intensity + 0.5 * x["folk_score"] / 5.0) / (1 + p / 20.0))
    max_density = max(densities) if densities else 1.0

    scored = []
    for i, x in enumerate(pool):
        vc = value_components(x, budget, median_price, max_density, axes)
        vc["_budget"], vc["_median"] = budget, median_price
        s = score_item(x, pref_vec, float(text_sims[i]), vc, cfg, weights)
        s["lat"], s["lng"] = x["lat"], x["lng"]
        scored.append(s)
    scored.sort(key=lambda d: -d["score"])
    return {
        "preference": pref.as_dict(),
        "budget": budget,
        "topk": topk,
        "embed_backend": embedder.backend,
        "item_count": len(pool),
        "median_price": median_price,
        "weights": weights or cfg["weights"],
        "ranking": scored[:topk],
        "full_ranking": [{"id": s["id"], "name": s["name"], "score": s["score"]} for s in scored],
    }
