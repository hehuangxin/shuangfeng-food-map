# 美食数据集说明

## 目录结构

| 路径 | 内容 |
|---|---|
| `raw/shuangfeng_raw_records.csv` | 原始采集记录 32 条（含重复、脏价格、手机号、无坐标、越界坐标、幻觉样本），用于演示清洗流程 |
| `processed/foods.csv` | **主数据集** 27 条，清洗/核验/脱敏后 |
| `processed/foods.geojson` | 25 个带坐标点位的 GCJ-02 点位数据（同时复制一份到 `web/foods.geojson`） |
| `processed/quarantine.csv` | 3 条隔离样本（2 条幻觉 + 1 条越界），保留供幻觉对照实验使用 |
| `processed/clean_report.json` | 清洗统计 |
| `provenance/sources.md` | `source_id` → 来源 → 用途 → 可信等级映射 |
| `provenance/verification_log.csv` | 逐条审计日志（去重、脱敏、隔离、入库、价格与坐标精度判定） |

## 字段字典（`processed/foods.csv`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | `SF001`… 稳定主键 |
| `name` | str | 名称（门店/特产/集市/宴席/文化地标） |
| `category` | enum | 米粉店、米粉店群、特产门店、作坊、特产、小吃/特产、湘菜馆、宴席民俗、集市、文化地标、行业协会、外来对照 |
| `town` | str | 乡镇/街道 |
| `address` | str | 详细地址（无门牌时写村镇/片区） |
| `lat`, `lng` | float | GCJ-02 坐标；空值表示无点位 |
| `coord_precision` | enum | POI级 / 乡镇级 / 门牌级近似 / 村域·镇域近似 / 无点位 |
| `price_avg`, `price_low`, `price_high` | float | 人均价格（元）与区间 |
| `price_basis` | enum | 多源区间 / 公开来源 / 报道折算 / 估算(需复核) / 缺失 / 公开信息:免费 |
| `is_food` | 0/1 | 是否进入推荐排序池（文化地标、行业协会为 0，仅用于地图与路线） |
| `taste_text` | str | **口味特点**（作业要求字段） |
| `taste_<axis>` × 10 | float 0–5 | 由透明关键词表从 `taste_text` 推导的口味轴：spicy/salty/sweet/sour/smoked/starchy/light/rich/sauce/soup |
| `folk_text` | str | **本地风土背景**（作业要求字段） |
| `folk_score` | float 0–5 | 由可核验的遗产/地理标志/非遗/赶集/传承年限关键词推导的风土强度 |
| `chain_or_nonlocal` | 0/1 | 外来风味/连锁对照标记（用于反网红化惩罚） |
| `hype_risk` | float 0–1 | 网红化程度（网红/打卡/出片/排队/热榜等） |
| `verified` | 0/1 | 是否有可信来源支撑 |
| `claim_flags` | str | `\|` 分隔：传说待考、价格估算、坐标近似、推论需复核、无坐标、价格缺失、来源冲突已取区间 |
| `source_ids` | str | `\|` 分隔，映射到 `provenance/sources.md` 与 `docs/REFERENCES.md` |
| `source_url` | str | 主要来源 URL |
| `desensitized` | 1 | 已完成脱敏（恒为 1） |
| `open_hint` | str | 采集备注（营业时间、赶集日、来源冲突等） |

## 清洗、核验、脱敏规则（`src/data_clean.py`）

1. **隔离**：`category ∈ {疑似幻觉, 越界样本}` 或坐标落在双峰县围栏 `lat 27.10–27.68 / lng 111.90–112.55` 之外 → `quarantine.csv`，不做静默删除；
2. **脱敏**：手机号/固话字段**直接置空且不落盘**（最小必要原则，不保留掩码片段），共 5 处；门店名、地址、人均价格属公开经营信息，保留用于地图展示；
3. **去重**：归一化店名（去行政区前缀与括号分店后缀）后合并，共 2 条；合并多源价格为区间，例如梁记米粉 8–12 元（腾讯地图 12 / 携程 8 / 大众点评 8 / 用户点评 10）；
4. **价格归一**：脏文本 `￥8`、`人均12元`、`7.9-29.9元/瓶`、`一般每碗七八元`、`NULL` → 数值 + 区间 + 依据；估算价一律带 `价格估算` 并参与降权；
5. **坐标核验**：GCJ-02 统一，围栏外剔除；近似坐标标注精度等级，地图中可见；
6. **可解释打标**：口味轴与 `folk_score` 由 `config/default.json` 的关键词表推导，不由大模型自由生成；
7. **审计**：每一步写入 `verification_log.csv`，可 `git diff` 复核。

## 已知局限

- 27 条为示范规模，非县域全量门店普查；文化地标与行业协会不参与排序。
- 2 条无坐标、16 条为近似坐标；价格有 7 条为估算、部分为报道折算。所有这些都在 `claim_flags` 中显式标注，并在打分时降权。
- 门店价格、营业时间、赶集日、景区门票为强时效信息，建议每 180 天复核一次。
