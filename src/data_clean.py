"""采集 → 清洗 → 核验 → 脱敏 的可复现流水线。

运行： python -m src.cli clean-data
输入： data/raw/shuangfeng_raw_records.csv（含重复、噪声、越界坐标、幻觉样本、手机号）
输出： data/processed/foods.csv / foods.geojson / quarantine.csv / verification_log.csv / clean_report.json

设计原则：
1. 任何被丢弃/改写的记录都留下可审计的核验日志，不做静默删除；
2. 手机号等个人联系方式直接删除（不掩码残存），符合最小必要原则；
3. 坐标必须落在双峰县地理围栏内，否则隔离；近似坐标显式标注精度等级；
4. 口味向量由可解释的关键词表推导，而不是让大模型"自由打标"。
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from .config import CFG, RAW_DIR, PROCESSED_DIR, PROVENANCE_DIR, TRUSTED_SOURCE_PREFIXES

RAW_FILE = RAW_DIR / "shuangfeng_raw_records.csv"

# ---------------------------------------------------------------- 工具函数

CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
          "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def parse_price(text: str) -> tuple[float | None, float | None, float | None, str]:
    """把脏价格文本解析成 (均价, 下界, 上界, 价格依据)。"""
    t = (text or "").strip()
    if not t or t.upper() == "NULL" or "面议" in t:
        return None, None, None, "缺失"
    if "免费" in t or "免门票" in t:
        return 0.0, 0.0, 0.0, "公开信息:免费"
    basis = "公开来源"
    if "估算" in t:
        basis = "估算(需复核)"
    elif "折算" in t or "报道" in t:
        basis = "报道折算"
    # 中文约数，如"七八元"
    m = re.search(r"([一二三四五六七八九])([一二三四五六七八九])元", t)
    if m and m.group(1) in CN_NUM and m.group(2) in CN_NUM:
        lo, hi = CN_NUM[m.group(1)], CN_NUM[m.group(2)]
        return (lo + hi) / 2, float(lo), float(hi), basis
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    # 过滤明显是折算说明里的数字（如 20元/公斤）与年份
    if "折算" in t and nums:
        nums = nums[:1]
    nums = [n for n in nums if 0 < n < 500]
    if not nums:
        return None, None, None, "缺失"
    lo, hi = min(nums), max(nums)
    avg = (lo + hi) / 2 if len(nums) > 1 or "-" in t or "—" in t else lo
    return round(avg, 2), lo, hi, basis


def norm_name(name: str) -> str:
    """归一化店名用于去重：去行政区前缀、去括号分店后缀、去常见店名缀词。"""
    s = re.sub(r"[（(].*?[)）]", "", name or "")
    s = s.replace("双峰县", "").replace("湖南省娄底市", "")
    s = re.sub(r"\s+", "", s)
    return s.strip()


def parse_coord(text: str) -> tuple[float | None, float | None]:
    t = (text or "").strip()
    if not t:
        return None, None
    parts = re.split(r"[,，\s]+", t)
    try:
        lat, lng = float(parts[0]), float(parts[1])
        return lat, lng
    except (ValueError, IndexError):
        return None, None


def in_fence(lat: float, lng: float) -> bool:
    g = CFG["geo_fence"]
    return g["lat_min"] <= lat <= g["lat_max"] and g["lng_min"] <= lng <= g["lng_max"]


def axis_scores(taste_text: str, axes: list[str], keywords: dict) -> dict[str, float]:
    """可解释的口味轴打分：关键词命中数 → 0~5。"""
    t = taste_text or ""
    out = {}
    for ax in axes:
        hits = sum(1 for kw in keywords[ax] if kw in t)
        out[ax] = round(min(5.0, hits * 1.25), 2)
    return out


HERITAGE_KW = ["国家地理标志", "地理标志", "非遗", "全国重点", "老字号", "赶集", "民谣",
               "传承", "百年", "新华社", "政府", "通告", "明代", "崇祯", "同治", "清末",
               "全国名特优新", "AAAA", "4A", "女杰", "侯府", "作坊", "187", "1987", "1996"]
HYPE_KW = ["网红", "打卡", "出片", "排队", "热榜", "奶茶", "芝士", "出圈", "种草"]


def folk_score(folk_text: str, category: str) -> float:
    t = folk_text or ""
    hits = sum(1 for k in HERITAGE_KW if k in t)
    base = min(4.0, hits * 0.8 + min(1.0, len(t) / 120))
    if category in ("文化地标", "行业协会"):
        base = max(base, 4.0)
    return round(min(5.0, base), 2)


def hype_risk(row: dict) -> float:
    blob = " ".join([row["name"], row["taste_text"], row["folk_text"], row["collector_note"]])
    hits = sum(1 for k in HYPE_KW if k in blob)
    return round(min(1.0, 0.05 + hits * 0.3), 2)


def claim_flags(row: dict, price_basis: str) -> list[str]:
    flags: list[str] = []
    blob = " ".join([row["folk_text"], row["collector_note"], row["taste_text"]])
    if any(k in blob for k in ["传说", "贡品", "据考证", "据传", "两说"]):
        flags.append("传说待考")
    if "估算" in price_basis or "估算" in row["price_text"]:
        flags.append("价格估算")
    if "近似" in row["collector_note"] or "镇级坐标" in row["collector_note"]:
        flags.append("坐标近似")
    if any(k in blob for k in ["合理关联", "关联推论", "推论"]):
        flags.append("推论需复核")
    if "冲突" in row["collector_note"] or "不一致" in row["collector_note"]:
        flags.append("来源冲突已取区间")
    if not row["lat_lng_text"].strip():
        flags.append("无坐标")
    if "缺失" in price_basis:
        flags.append("价格缺失")
    return flags


def coord_precision(row: dict, lat: float | None) -> str:
    if lat is None:
        return "无点位"
    note = row["collector_note"]
    if "村域近似" in note or "街道近似" in note or "镇域近似" in note:
        return "村域/镇域近似"
    if "门牌级近似" in note or "近似坐标" in note:
        return "门牌级近似"
    if "镇级坐标" in note or "行政地名" in note:
        return "乡镇级"
    return "POI级"


# ---------------------------------------------------------------- 主流程

def run(verbose: bool = True) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PROVENANCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_FILE, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    log: list[dict] = []
    quarantine: list[dict] = []
    kept: list[dict] = []

    def note(raw_id, action, reason, detail=""):
        log.append({"raw_id": raw_id, "action": action, "reason": reason, "detail": detail})

    for r in rows:
        rid = r["raw_id"]
        # 1) 幻觉 / 越界样本：先隔离，不进入主数据集
        if r["category"] in ("疑似幻觉", "越界样本"):
            quarantine.append({**r, "quarantine_reason":
                               "无一手来源支撑的模型生成样本" if r["category"] == "疑似幻觉"
                               else "坐标超出双峰县地理围栏"})
            note(rid, "隔离", r["category"], r["name"])
            continue
        lat, lng = parse_coord(r["lat_lng_text"])
        if lat is not None and not in_fence(lat, lng):
            quarantine.append({**r, "quarantine_reason": "坐标超出双峰县地理围栏"})
            note(rid, "隔离", "geo_fence_reject", f"({lat},{lng})")
            continue
        # 2) 脱敏：删除联系方式，不保留任何片段
        if (r["phone"] or "").strip():
            note(rid, "脱敏", "删除手机号/固话等个人联系方式", "原字段已置空且不落盘")
        r["phone"] = ""
        kept.append(r)

    # 3) 去重：同归一化店名合并，保留信息最完整的一条，合并来源与价格区间
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        groups[norm_name(r["name"])].append(r)

    records: list[dict] = []
    axes = CFG["taste_axes"]
    for key, grp in groups.items():
        def richness(r):
            return (bool(r["lat_lng_text"].strip()), bool(parse_price(r["price_text"])[0] is not None),
                    len(r["folk_text"]), len(r["taste_text"]), len(r["address_text"]))
        grp.sort(key=richness, reverse=True)
        base = dict(grp[0])
        if len(grp) > 1:
            note(base["raw_id"], "合并去重", f"归一化键={key}", "并入: " + ",".join(x["raw_id"] for x in grp[1:]))
        srcs = sorted({x["source_id"] for x in grp})
        all_prices = [parse_price(x["price_text"]) for x in grp]
        lows = [p[1] for p in all_prices if p[1] is not None]
        highs = [p[2] for p in all_prices if p[2] is not None]
        avg, lo, hi, basis = parse_price(base["price_text"])
        if lows and highs:
            lo, hi = min(lows), max(highs)
            avg = round((lo + hi) / 2, 2)
            basis = "多源区间" if len(grp) > 1 else basis
        lat, lng = parse_coord(base["lat_lng_text"])
        sc = axis_scores(base["taste_text"], axes, CFG["axis_keywords"])
        flags = claim_flags(base, basis)
        verified = any(src.startswith(TRUSTED_SOURCE_PREFIXES) for src in srcs)
        is_food = base["category"] not in ("文化地标", "行业协会")
        rec = {
            "id": "SF%03d" % (len(records) + 1),
            "name": base["name"],
            "category": base["category"],
            "town": base["town"],
            "address": base["address_text"],
            "lat": lat if lat is not None else "",
            "lng": lng if lng is not None else "",
            "coord_precision": coord_precision(base, lat),
            "price_avg": avg if avg is not None else "",
            "price_low": lo if lo is not None else "",
            "price_high": hi if hi is not None else "",
            "price_basis": basis,
            "is_food": int(is_food),
            "taste_text": base["taste_text"],
            "folk_text": base["folk_text"],
            "folk_score": folk_score(base["folk_text"], base["category"]),
            **{f"taste_{a}": sc[a] for a in axes},
            "chain_or_nonlocal": int(base["category"] == "外来对照"),
            "hype_risk": hype_risk(base),
            "verified": int(verified),
            "claim_flags": "|".join(flags),
            "source_ids": "|".join(srcs),
            "source_url": base["source_url"],
            "desensitized": 1,
            "open_hint": base["collector_note"],
        }
        records.append(rec)
        note(base["raw_id"], "入库", f"→ {rec['id']}",
             f"价格={rec['price_avg']}({basis}) 坐标精度={rec['coord_precision']} flags={','.join(flags) or '无'}")

    # 4) 输出
    out_csv = PROCESSED_DIR / "foods.csv"
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    geo = {"type": "FeatureCollection", "name": "双峰县家乡美食地图点位",
           "crs": "GCJ-02", "features": []}
    for r in records:
        if r["lat"] == "":
            continue
        geo["features"].append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(r["lng"]), float(r["lat"])]},
            "properties": {k: v for k, v in r.items() if k not in ("lat", "lng")},
        })
    with open(PROCESSED_DIR / "foods.geojson", "w", encoding="utf-8") as f:
        json.dump(geo, f, ensure_ascii=False, indent=2)

    with open(PROCESSED_DIR / "quarantine.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(quarantine[0].keys()) if quarantine else ["raw_id"])
        w.writeheader()
        w.writerows(quarantine)

    with open(PROVENANCE_DIR / "verification_log.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["raw_id", "action", "reason", "detail"])
        w.writeheader()
        w.writerows(log)

    report = {
        "raw_records": len(rows),
        "after_geo_and_hallucination_filter": len(kept),
        "quarantined": len(quarantine),
        "deduplicated_records": len(records),
        "duplicates_merged": len(kept) - len(records),
        "desensitized_phone_fields": sum(1 for x in log if x["reason"] == "删除手机号/固话等个人联系方式"),
        "with_coordinates": len(geo["features"]),
        "coord_precision_counts": {k: sum(1 for r in records if r["coord_precision"] == k)
                                   for k in sorted({r["coord_precision"] for r in records})},
        "flagged_claims": {k: sum(1 for r in records if k in r["claim_flags"])
                           for k in ["传说待考", "价格估算", "坐标近似", "推论需复核", "无坐标", "来源冲突已取区间"]},
    }
    with open(PROCESSED_DIR / "clean_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if verbose:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    run()
