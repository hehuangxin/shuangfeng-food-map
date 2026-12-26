"""由已核验数据集 + 实验结果生成自包含交互式美食地图 web/index.html。

地图合规：腾讯地图 GL JS 代理模式（_TMapSecurityConfig，不含任何 key），GCJ-02 坐标；
底图服务不可用时自动降级为按真实经纬度投影的乡镇示意图，保证开源仓库离线可浏览。
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from .config import CFG, PROCESSED_DIR, WEB_DIR, EXPERIMENTS_DIR, ROOT
from .matcher import load_items, item_vector, value_components, _cos01
from .embedder import item_text
from .taste_parser import parse_preference
from .llm import OpenSourceLLM
from .evaluate import DEFAULT_QUERY

ROUTES = [
    {"name": "① 县城嗦粉·辣酱半日", "color": "#c0392b",
     "ids": ["SF001", "SF019", "SF007", "SF022", "SF010"],
     "desc": "从天青街的一碗青树坪干粉开始，走过蔡和森纪念馆（少年蔡和森曾在蔡广祥酱园学徒三年），到复兴街797号看三伏晒酱，再沿湄水河到女杰广场，最后以双峰合菜收尾。全程约 3 公里，人均约 10–51 元。"},
    {"name": "② 西乡米粉与墟市一日", "color": "#4b7a5a",
     "ids": ["SF006", "SF005", "SF016", "SF014", "SF015"],
     "desc": "青树坪镇主街 40 多家米粉店 → 刘祥娥两代老店 → 逢二、五、八、十的青树坪中心大市场赶集 → 五星村淮山基地 → 锁石坳老街豆豉。适合赶集日（公历尾数 2/5/8/10）前往，人均约 8–25 元。"},
    {"name": "③ 东乡侯府·红色·山水", "color": "#3f6a8f",
     "ids": ["SF021", "SF020", "SF012", "SF013"],
     "desc": "荷叶镇富厚堂（1865 年始建，全国重点文保）→ 井字镇光甲堂（蔡畅诞生地）→ 杏子铺镇测水老街油豆腐 → 溪口火焙鱼与水府庙库区。景区门票约 60 元，其余点位人均 15–40 元。"},
]

CULTURE = [
    {"title": "永丰辣酱：三伏晒酱，金秋出油",
     "text": "明崇祯年间永丰镇一带已家家晒酱，民谣「三两米，喷喷香，冇得菜，夹辣酱」流传至今。以本地灯笼椒、牛角椒配小麦黄豆，29 道工序、100 天日晒夜露，辣中带甜、酱香醇厚。2007 年获国家地理标志保护产品，制作技艺列入湖南省非遗。传曾国藩进献列为贡品、韩国辣酱源出永丰等说法属地方传说，本项目一律标注「传说待考」，不作为史实断言。",
     "source": "S-GOV-01、S-GOV-02、S-NEWS-01"},
    {"title": "青树坪米粉：一副箩担挑出的乡愁",
     "text": "1987 年王志生挑着一担箩筐在青树坪新十字路口摆摊，1996 年传给儿媳刘祥娥。用本地一级中籼米经七道工序制成干粉，久煮不糊、干炒不断；筒子骨与母鸡慢熬高汤，现炒红油肉臊，配花生米、煎蛋、葱花，辣而不呛、油而不腻。一般每碗七八元，是游子返乡第一口。",
     "source": "S-REDNET-01、S-HNRB-02、S-XHS-01、S-LDRB"},
    {"title": "双峰标准宴：多汤寡油，熏腊倒朴",
     "text": "双峰菜讲究药食同源、辣而不燥，四冷碟（永丰辣酱、腐乳、腊鱼嫩子、酸菜）加十二热菜（七层楼、合菜、淮山蒸仔排、腊味合炒、扣肉、水府活鱼等）与面点。花门镇「膀头肉」每桌至少两份，「五层楼」层层叠垒寓意步步高升，席末发塑料袋打包——这是本地酒席最真实的人情。",
     "source": "S-HNRB-01、S-GOV-10"},
    {"title": "赶集：逢二五八十的县城市井",
     "text": "青树坪 2018 年取缔马路市场迁入中心大市场，2020 年 10 月 2 日起赶集日由逢五逢十调整为逢二、五、八、十（公历）；甘棠、印塘湄水逢五逢十，新泽逢一逢六。糖油粑粑、米糖、米豆腐、辣酱、肉铺与篾匠染坊铁匠豆腐坊，是任何「必吃榜」都替代不了的县城市井。",
     "source": "S-GOV-05、S-GOV-06、S-GOV-07"},
    {"title": "名人故里：乡间侯府、光甲堂与女杰之乡",
     "text": "荷叶镇富厚堂为曾国藩第三故居，藏书曾达 30 余万卷；井字镇光甲堂是蔡和森、蔡畅童年居所，1900 年 5 月 14 日蔡畅诞生于此。2007 年全国妇联命名双峰为全国首个「中华女杰之乡」，女杰广场立葛健豪、唐群英、秋瑾、向警予、蔡畅、曾宝荪、王灿芝、曾宪植 8 位雕像。",
     "source": "S-TMAP-06、S-GOV-08、S-GOV-09"},
    {"title": "农机与书画：米食底脉与文人雅集",
     "text": "双峰被称为「中国农业机械之乡」，清代镰刀闻名四方，家用碾米机一度占全国六成以上份额，2025 年小农机产值 66.15 亿元——碾米传统与本地米粉、米粑、米豆腐的米食底脉相通。走马街镇 2008 年获「中国民间文化（书画）艺术之乡」，从王憨山到 80 余个书画工作室，文人雅集常佐以腊味与辣酱。",
     "source": "S-GOV-11、S-NEWS-03（关联推论已在数据中标注复核）"},
]

ANTI_HYPE = ("本图刻意不设「必吃榜」「打卡清单」。排序包含风土加成（folk）与反网红化惩罚"
             "（hype_risk、chain_or_nonlocal、未核验陈述），并保留赶集日、老街作坊、宴席民俗等"
             "低客单价、低传播度但高本地真实性的点位；文化介绍只复述已核验的 folk_text，"
             "传说与估算一律打标签。目的是让推荐像本地人带路，而不是流量榜单。")


def run() -> dict:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    items = load_items()
    cfg = CFG
    axes = cfg["taste_axes"]
    results = json.loads((EXPERIMENTS_DIR / "results_main.json").read_text(encoding="utf-8"))
    clean = json.loads((PROCESSED_DIR / "clean_report.json").read_text(encoding="utf-8"))

    pref = parse_preference(DEFAULT_QUERY, cfg, OpenSourceLLM())
    budget = results.get("budget", 30.0)
    priced = [x["price_avg"] for x in items if x["is_food"] == 1 and x["price_avg"] > 0]
    median = float(np.median(priced)) if priced else 20.0
    dens = []
    for x in items:
        p = x["price_avg"] or median
        inten = float(np.mean([x[f"taste_{a}"] for a in axes])) / 5.0
        dens.append((0.5 * inten + 0.5 * x["folk_score"] / 5.0) / (1 + p / 20.0))
    maxd = max(dens) if dens else 1.0

    from .matcher import build_explanation
    pv = np.array(pref.vector(axes), dtype=np.float32)
    web_items = []
    for x in items:
        auth = 0.5 * x["verified"] + 0.5 * (1.0 if x["coord_precision"] in ("POI级", "乡镇级") else 0.4)
        web_items.append({
            "id": x["id"], "name": x["name"], "category": x["category"], "town": x["town"],
            "address": x["address"], "lat": x["lat"] or None, "lng": x["lng"] or None,
            "coord_precision": x["coord_precision"], "price": x["price_avg"] or None,
            "price_basis": x["price_basis"], "folk": x["folk_score"],
            "taste_text": x["taste_text"], "folk_text": x["folk_text"],
            "source_ids": x["source_ids"], "flags": x["claim_flags"], "verified": x["verified"],
            "chain": x["chain_or_nonlocal"], "hype": x["hype_risk"], "auth": round(auth, 3),
            "is_food": x["is_food"],
            "why": build_explanation(x, pv, axes, cfg["taste_axis_labels"]),
            **{f"taste_{a}": x[f"taste_{a}"] for a in axes},
        })

    stats = [
        ["原始采集记录", f"{clean['raw_records']} 条"],
        ["清洗核验后入库", f"{clean['deduplicated_records']} 条"],
        ["隔离幻觉/越界样本", f"{clean['quarantined']} 条"],
        ["脱敏删除联系方式", f"{clean['desensitized_phone_fields']} 处"],
        ["本地真实性断言", f"{results['assertions']['passed']}/{results['assertions']['total']} 通过"],
        ["完整模型 nDCG@5", str(results["systems"]["M_full"]["metrics"]["ndcg@5"])],
        ["风土保留率（M vs B0）",
         f"{results['systems']['M_full']['metrics']['folk_retention']} vs {results['systems']['B0_price_only']['metrics']['folk_retention']}"],
        ["无接地基线幻觉率", str(results["ungrounded_baseline"]["hallucination_rate"])],
        ["嵌入后端", results["runtime"]["embed_backend"]],
    ]

    data = {
        "axes": axes, "axisLabels": cfg["taste_axis_labels"], "items": web_items,
        "routes": ROUTES, "culture": CULTURE, "antiHype": ANTI_HYPE,
        "weights": cfg["weights"], "penalties": cfg["penalties"],
        "defaultAxes": pref.axes, "median": median, "maxDensity": maxd,
        "stats": stats, "backend": results["runtime"]["embed_backend"],
        "reco": results["recommendation_top8"],
    }
    tpl = (WEB_DIR / "template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, ensure_ascii=False) + ";")
    (WEB_DIR / "index.html").write_text(html, encoding="utf-8")
    shutil.copy(PROCESSED_DIR / "foods.geojson", WEB_DIR / "foods.geojson")
    return {"output": str(WEB_DIR / "index.html"), "items": len(web_items),
            "points": sum(1 for x in web_items if x["lat"]), "routes": len(ROUTES)}


if __name__ == "__main__":
    print(run())
