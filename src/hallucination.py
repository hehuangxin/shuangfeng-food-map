"""大模型美食信息幻觉风险：断言核验集 + 三层闸门 + 生成结果接地检查。

幻觉类型（针对县域美食场景归纳）：
H1 虚构门店/菜品      H2 地址或乡镇错置     H3 价格编造或过期
H4 历史典故当史实      H5 特产归属张冠李戴   H6 网红化模板流水推荐
H7 坐标越界/坐标系混用
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import CFG, PROCESSED_DIR, PROVENANCE_DIR

HALLUCINATION_TYPES = {
    "H1": "虚构门店/菜品", "H2": "地址或乡镇错置", "H3": "价格编造或过期",
    "H4": "历史典故当史实", "H5": "特产归属张冠李戴", "H6": "网红化模板流水推荐",
    "H7": "坐标越界/坐标系混用",
}


def _find(items, key: str):
    return next((x for x in items if key in x["name"]), None)


ASSERTIONS = [
    {"id": "A01", "type": "H5", "claim": "永丰辣酱为国家地理标志保护产品、省级非遗",
     "source": "S-GOV-01", "check": lambda it, q, cfg: bool(_find(it, "永丰辣酱(复兴街")) and
        "国家地理标志" in _find(it, "永丰辣酱(复兴街")["folk_text"]},
    {"id": "A02", "type": "H3", "claim": "青树坪米粉一般每碗七八元",
     "source": "S-REDNET-01 / S-LDRB", "check": lambda it, q, cfg:
        bool(_find(it, "刘祥娥")) and 6.5 <= _find(it, "刘祥娥")["price_avg"] <= 9.0},
    {"id": "A03", "type": "H4", "claim": "青树坪赶集日自2020-10-02起为逢二、五、八、十（公历）",
     "source": "S-GOV-05", "check": lambda it, q, cfg:
        bool(_find(it, "青树坪中心大市场")) and "逢二五八十" in _find(it, "青树坪中心大市场")["folk_text"]},
    {"id": "A04", "type": "H2", "claim": "富厚堂（曾国藩故居）在荷叶镇富托村，门票约60元",
     "source": "S-TMAP-06", "check": lambda it, q, cfg:
        bool(_find(it, "富厚堂")) and _find(it, "富厚堂")["town"] == "荷叶镇"
        and _find(it, "富厚堂")["price_avg"] == 60.0},
    {"id": "A05", "type": "H2", "claim": "光甲堂（蔡和森蔡畅故居）在井字镇杨球村",
     "source": "S-GOV-08", "check": lambda it, q, cfg:
        bool(_find(it, "光甲堂")) and _find(it, "光甲堂")["town"] == "井字镇"},
    {"id": "A06", "type": "H5", "claim": "双峰标准宴含七层楼、合菜、淮山蒸仔排",
     "source": "S-HNRB-01", "check": lambda it, q, cfg:
        bool(_find(it, "标准宴")) and all(k in _find(it, "标准宴")["name"] + _find(it, "标准宴")["taste_text"]
                                        for k in ["七层楼", "合菜", "淮山蒸仔排"])},
    {"id": "A07", "type": "H7", "claim": "所有点位坐标落在双峰县地理围栏内",
     "source": "geo_fence", "check": lambda it, q, cfg: all(
        (x["lat"] == 0 or (cfg["geo_fence"]["lat_min"] <= x["lat"] <= cfg["geo_fence"]["lat_max"]
                           and cfg["geo_fence"]["lng_min"] <= x["lng"] <= cfg["geo_fence"]["lng_max"]))
        for x in it)},
    {"id": "A08", "type": "H4", "claim": "永丰辣酱为三伏晒酱、金秋出油、29道工序、100天日晒夜露",
     "source": "S-GOV-01 / S-GOV-02", "check": lambda it, q, cfg:
        bool(_find(it, "永丰辣酱(复兴街")) and "29道工序" in _find(it, "永丰辣酱(复兴街")["folk_text"]},
    {"id": "A09", "type": "H5", "claim": "青树坪淮山2026年入选全国名特优新农产品",
     "source": "S-GOV-03", "check": lambda it, q, cfg:
        bool(_find(it, "青树坪淮山")) and "全国名特优新" in _find(it, "青树坪淮山")["folk_text"]},
    {"id": "A10", "type": "H4", "claim": "女杰广场立有8位女杰雕像，双峰为全国首个中华女杰之乡",
     "source": "S-GOV-09", "check": lambda it, q, cfg:
        bool(_find(it, "女杰广场")) and "8位女杰雕像" in _find(it, "女杰广场")["folk_text"]},
    {"id": "A11", "type": "H1", "claim": "「曾国藩御赐辣酱宴酒楼」「双峰网红芝士辣酱奶茶」不在主数据集",
     "source": "S-UNVERIFIED-01/02", "check": lambda it, q, cfg:
        any("御赐辣酱宴" in str(x) for x in q) and not any("御赐辣酱宴" in x["name"] for x in it)},
    {"id": "A12", "type": "H4", "claim": "含「传说/贡品/据考证」的陈述必须带 claim_flags=传说待考",
     "source": "S-GOV-01", "check": lambda it, q, cfg:
        all("传说待考" in x["claim_flags"] for x in it if "贡品" in x["folk_text"])},
    {"id": "A13", "type": "H3", "claim": "估算价格必须标注「价格估算」而非当作实测价",
     "source": "clean pipeline", "check": lambda it, q, cfg:
        all("价格估算" in x["claim_flags"] for x in it if "估算" in x["price_basis"])},
    {"id": "A14", "type": "H6", "claim": "外来风味对照组不被当作本地主线推荐",
     "source": "S-360-01", "check": lambda it, q, cfg:
        bool(_find(it, "遵义羊肉粉")) and _find(it, "遵义羊肉粉")["chain_or_nonlocal"] == 1},
]


def run_assertions(items: list[dict], quarantine: list[dict], cfg: dict | None = None) -> dict:
    cfg = cfg or CFG
    qrows = [str(r) for r in quarantine]
    out = []
    for a in ASSERTIONS:
        try:
            ok = bool(a["check"](items, qrows, cfg))
        except Exception as e:
            ok = False
            a = {**a, "error": type(e).__name__}
        out.append({"id": a["id"], "type": a["type"], "claim": a["claim"],
                    "source": a["source"], "passed": ok})
    return {"total": len(out), "passed": sum(1 for x in out if x["passed"]),
            "pass_rate": round(sum(1 for x in out if x["passed"]) / len(out), 4),
            "assertions": out}


def check_generated_claims(claims: list[dict], items: list[dict], quarantine: list[dict],
                           cfg: dict | None = None) -> dict:
    """L2/L3 接地检查：对任何生成式输出逐条核验主体、价格、地址、来源。"""
    cfg = cfg or CFG
    known = {x["name"]: x for x in items}
    towns = {x["town"] for x in items}
    quarantined_names = {str(r.get("name", "")) for r in quarantine}
    results = []
    for c in claims:
        reasons = []
        name = str(c.get("name", ""))
        hit = known.get(name)
        if not hit:
            reasons.append("H1:主体不在已核验数据集" if name not in quarantined_names
                           else "H1:主体已被隔离为幻觉样本")
        else:
            if "price" in c and c["price"] is not None:
                p = float(c["price"])
                lo, hi = hit["price_low"] or 0, hit["price_high"] or 0
                if hi and not (lo * 0.8 <= p <= hi * 1.2):
                    reasons.append("H3:价格超出已核验区间")
            if c.get("town") and c["town"] not in towns:
                reasons.append("H2:乡镇不在双峰县乡镇表")
            if hit["town"] and c.get("town") and c["town"] != hit["town"]:
                reasons.append("H2:乡镇与已核验地址不一致")
        if not c.get("source_ids"):
            reasons.append("L2:无可追溯来源")
        if any(k in str(c.get("claim", "")) for k in ["宫廷贡品", "御赐", "祖传秘方", "必吃榜", "网红打卡"]):
            if "传说待考" not in str(c.get("flags", "")):
                reasons.append("H4/H6:典故或网红话术未标注待考")
        results.append({"name": name, "grounded": not reasons, "reasons": reasons})
    n = len(results) or 1
    return {"claims": results, "total": len(results),
            "grounded": sum(1 for r in results if r["grounded"]),
            "hallucination_rate": round(sum(1 for r in results if not r["grounded"]) / n, 4)}


def guard_layers() -> list[dict]:
    """三层闸门方案（报告用）。"""
    return [
        {"layer": "L1 生成前·结构约束", "methods": [
            "口味解析只输出白名单内的 10 个口味轴与 [-5,5] 数值，越界键自动丢弃并计数",
            "门店/乡镇/类别必须来自已核验数据集的枚举，禁止模型新造实体",
            "坐标统一 GCJ-02，且必须落在双峰县地理围栏 lat 27.10~27.68 / lng 111.90~112.55",
        ], "code": "src/taste_parser.py, src/data_clean.py#in_fence"},
        {"layer": "L2 生成中·检索接地 (RAG)", "methods": [
            "推荐只从 foods.csv 已核验条目中打分排序，模型不生成新条目",
            "每条输出强制携带 source_ids / price_basis / coord_precision / claim_flags",
            "文化介绍仅复述 folk_text，并以「据…」引出，不新增史实断言",
        ], "code": "src/matcher.py, src/hallucination.py#check_generated_claims"},
        {"layer": "L3 生成后·交叉核验", "methods": [
            "14 条本地真实性断言集自动回归（A01~A14）",
            "政府门户/腾讯地图 POI/媒体报道三方交叉；价格取多源区间而非单点",
            "传说、估算价、近似坐标、推论性关联一律打标签并降权，需本地人复核",
        ], "code": "src/hallucination.py#run_assertions, data/provenance/verification_log.csv"},
    ]


def load_quarantine() -> list[dict]:
    import csv
    p = PROCESSED_DIR / "quarantine.csv"
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
