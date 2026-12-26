# 双峰县 · 家乡美食地图

> 基于开源大模型 + 向量嵌入，构建贴合个人口味、高性价比的家乡美食地图
> 家乡设定：**湖南省娄底市双峰县**（县级样本，天然适合检验"反网红化"与"本地真实性"）

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](#许可证)
[![Data](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-green.svg)](#许可证)
[![GitHub Repo](https://img.shields.io/badge/GitHub-hehuangxin%2Fshuangfeng--food--map-blue?logo=github)](https://github.com/hehuangxin/shuangfeng-food-map)

## 这个仓库做了什么

| 作业要求 | 交付物 |
|---|---|
| 收集特产/门店数据，清洗、核验、脱敏 | `data/raw/`、`data/processed/foods.csv` + `foods.geojson`、`src/data_clean.py`、`data/provenance/verification_log.csv` |
| 开源大模型 + 向量嵌入的个性化口味匹配与性价比打分 | `src/llm.py`、`src/taste_parser.py`、`src/embedder.py`、`src/matcher.py`、`src/cli.py` |
| 多模态能力生成可视化地图、点位、路线、美食文化介绍 | `web/index.html`（腾讯地图 GL JS + 离线示意降级）、`src/build_map.py` |
| 评估方案、本地真实性验证、幻觉风险与校验、反网红化思考 | `report/对照实验报告.md`、`docs/风土人情与反网红化设计.md`、`src/hallucination.py`、`src/evaluate.py` |
| 参考文献 | `docs/REFERENCES.md`（33 条，含政府门户/权威媒体/POI/技术文献） |
| 托管至开源仓库 | 本仓库（MIT + CC BY-NC-SA 4.0 双许可，含 `CITATION.cff`） |

## 快速开始

```bash
git clone https://github.com/hehuangxin/shuangfeng-food-map.git && cd shuangfeng-food-map
pip install -r requirements.txt

python -m src.cli clean-data     # 32 条原始 → 27 条入库（3 隔离 / 2 合并 / 5 处脱敏）
python -m src.cli verify         # 14 条本地真实性断言
python -m src.cli recommend --query "爱重辣、酱香、熏腊，预算20元" --budget 20 --topk 8
python -m src.cli evaluate       # 对照实验 + 消融 + 幻觉基线
python -m src.cli build-map      # 生成 web/index.html
python -m src.cli all            # 一键全流程
```

打开 `web/index.html` 即可浏览交互地图（在 WorkBuddy 预览中会自动加载腾讯地图底图；离线/线上静态托管时自动降级为按真实 GCJ-02 经纬度投影的乡镇示意图，**功能完整不缺失**）。

可选开源模型接入：

```bash
pip install sentence-transformers          # 自动切换 BAAI/bge-small-zh-v1.5 (Apache-2.0)
ollama pull qwen2.5:3b-instruct && ollama serve   # 自动启用受约束 JSON 偏好解析
```

两者均不可用时全流程仍可完整复现，且 `experiments/results_main.json#runtime` 会**如实记录降级状态**，绝不伪造模型输出。

## 方法速览

```
口味偏好文本 ──[开源 LLM 受约束 JSON / 规则降级 + 白名单闸门]──> 10 维口味向量 p
门店文档(口味特点 + 风土背景 + 名称 + 乡镇 + 类别) ──[BGE / 离线 TF-IDF-SVD]──> 文档向量 d_i

score = 0.38·cos(p, a_i) + 0.22·语义相似 + 0.22·性价比 + 0.13·风土 + 0.05·可核验性
        − 外来连锁 0.18 − 网红化 0.10 − 未核验陈述 0.12 − 超预算 0.30
```

- **口味轴**由透明关键词表从「口味特点」推导，不由大模型自由打标；
- **性价比** = 预算可负担 + 相对便宜度 + 单位价格的风味/风土密度；
- **风土项**由地理标志/非遗/全国重点文保/赶集/传承年限等可核验关键词推导；
- 每条推荐输出 `why` 可解释归因 + `source_ids` + `claim_flags` + `coord_precision`。

## 实验结果快照

| 系统 | nDCG@5 | P@5 | 风土保留 | 均价 |
|---|---:|---:|---:|---:|
| B0 纯价格 | 0.8196 | 0.60 | 0.20 | 8.40 |
| B2 纯向量 | 0.6839 | 0.60 | 0.20 | 29.70 |
| **M 完整模型** | **1.0000** | **1.00** | **0.60** | 13.78 |
| M−folk | 0.8416 | 0.60 | 0.20 | 8.40 |
| M−penalty | 0.9031 | 0.80 | 0.40 | 11.28 |

- 14/14 本地真实性断言通过；无接地生成式基线幻觉率 1.00（模拟基线，已标注）。
- 关键负面结果：**M−embedding 无损失**（小样本结构化场景，文本嵌入边际收益为零）。
- 详细分析见 `report/对照实验报告.md`。

## 目录结构

```
├── config/default.json          口味轴、关键词表、权重、地理围栏、模型配置
├── config/golden.json           本地真实性标注集（3 档）
├── data/raw/                    原始采集（含噪声与幻觉样本）
├── data/processed/              主数据集 / geojson / 隔离区 / 清洗报告
├── data/provenance/             来源清单 + 逐条核验日志
├── src/                         清洗、嵌入、LLM、口味解析、打分、幻觉校验、评估、地图生成、CLI
├── experiments/                 对照实验结果
├── report/                      对照实验报告
├── docs/                        参考文献、风土与反网红化设计
└── web/                         交互式美食地图（index.html / template.html / foods.geojson）
```

## 地图与合规

- 底图使用**腾讯地图 JavaScript GL**（`_TMapSecurityConfig` 密钥代理模式），SDK URL 不带 `key`，前端不内嵌任何密钥；占位符 `__WB_HTTP_PORT__` / `__WB_TMAP_SECRET__` 由 WorkBuddy 运行时替换；坐标系 GCJ-02。
- 不使用 Google Maps / Mapbox / Leaflet+OSM 等不合规底图；标注点位为公开经营场所与公开文化地标，未收集任何个人签到位置。
- 门店电话等个人联系方式在 `data_clean.py` 中**直接删除且不落盘**；地址与人均价格属公开经营信息。
- 数据仅用于课程作业与非商业研究，价格/赶集日/门票以当地当日公示为准。

## 已知局限

- 27 条为示范规模，不是县域全量普查；2 条无坐标、16 条近似坐标、7 条估算价，均已标注并降权；
- 标注集来自公开来源交叉核验，尚无本地人问卷，存在同源偏差；
- 逐点打分无乡镇多样性重排，Top5 仅覆盖 2 个乡镇（用三条游览路线在地图层补偿）；
- 本次 LLM 未启动、BGE 未安装，偏好解析与嵌入均走可复现的规则/离线降级后端。

## 许可证

- **代码**：MIT（见 `LICENSE`）
- **数据集与文化文本**：CC BY-NC-SA 4.0，署名需包含"双峰县家乡美食地图项目"及 `docs/REFERENCES.md` 中的原始来源；禁止商业使用，衍生数据集需同样许可。
- 引用的政府门户、媒体报道、地图 POI 数据版权归原作者所有，本项目仅作非商业研究性引用。

若用于论文/作业引用，见 `CITATION.cff`。
