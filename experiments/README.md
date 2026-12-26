# 实验产物

由 `python -m src.cli evaluate` 一键生成，随机种子 `20261226`（`config/default.json#random_seed`）。

| 文件 | 内容 |
|---|---|
| `results_main.json` | 完整实验记录：runtime（后端/LLM 状态）、8 个系统的 Top5 与指标、预算敏感性、无接地生成基线、14 条断言、三层闸门、推荐 Top8 |
| `metrics.csv` | 指标宽表，便于直接绘图或写报告 |

## 系统命名

| 名称 | 含义 |
|---|---|
| B0_price_only | 只按人均价格升序 |
| B1_keyword_rule | 仅结构化口味轴匹配 |
| B2_embedding_only | 口味轴 0.4 + 文本嵌入 0.6，无性价比/风土/惩罚 |
| B3（结果中 `ungrounded_baseline`） | 无检索接地的生成式基线，度量幻觉率 |
| M_full | 完整模型 |
| M_minus_embedding / value / folk / penalty | 逐项消融 |

## 本次运行实测（见 `results_main.json#runtime`）

- 嵌入后端：`char-tfidf-svd(offline)`（`sentence-transformers` 未安装，自动离线降级）；
- 大模型：`qwen2.5:3b-instruct` 未启动（`available=false`），偏好解析走规则降级；
- 候选池：27 条记录、20 条 `is_food=1` 参与排序；标注集 20 条；
- 断言 14/14 通过；无接地基线幻觉率 1.00（`simulated=true`，明确标注为确定性模拟而非真实 LLM 输出）。

**复现提示**：安装 `sentence-transformers` 会自动切换到 `BAAI/bge-small-zh-v1.5`；启动 `ollama serve` 并拉取 `qwen2.5:3b-instruct` 后，偏好解析会走 LLM 受约束 JSON，越界键数量记录在 `runtime.llm_out_of_schema`。两种后端变化都会使指标略有不同，请一并引用 `runtime` 字段。
