"""个人口味偏好解析：开源大模型（受约束 JSON）+ 可解释规则降级。

幻觉闸门 L1（结构约束）：模型只能输出白名单内的 10 个口味轴、[-5,5] 的数值、
以及数据集中真实存在的类别/乡镇词；越界键与越界词被丢弃并计数，作为幻觉观测值。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict

from .config import CFG
from .llm import OpenSourceLLM, parse_json_loose

SYSTEM = (
    "你是湘中双峰县本地饮食口味解析器。只输出严格 JSON，不输出解释、不输出 Markdown。"
    "你只能使用给定的口味轴白名单，不得创造新店铺、新菜名、新地址或新价格。"
)

PROMPT_TMPL = """任务：把用户的口味偏好解析成结构化向量，用于家乡美食推荐打分。

口味轴白名单（只能用这些键）：{axes}
轴含义：{labels}

要求：
1) axes: 字典，键必须来自白名单，值为 -5~5 的整数；正数=喜欢，负数=排斥，0=未提及。
2) budget: 数字或 null，表示人均预算（元）；未提及填 null。
3) keywords: 数组，只能从这份词表里挑选：{allowed_words}
4) 严格 JSON，形如 {{"axes":{{"spicy":5}},"budget":25,"keywords":["重辣","酱香"]}}

用户原话：{text}
"""


@dataclass
class Preference:
    raw: str
    axes: dict[str, float]
    budget: float | None
    keywords: list[str] = field(default_factory=list)
    backend: str = "rules"
    out_of_schema: list[str] = field(default_factory=list)

    def vector(self, axes: list[str]) -> list[float]:
        return [float(self.axes.get(a, 0.0)) for a in axes]

    def canonical_text(self, axes: list[str], labels: dict) -> str:
        """把偏好向量还原为可嵌入的中文描述，使查询与文档文本处于同一语义空间。"""
        pos = [labels[a] for a in axes if self.axes.get(a, 0) >= 2]
        neg = [labels[a] for a in axes if self.axes.get(a, 0) <= -2]
        s = "喜欢" + "、".join(pos) if pos else "口味随和"
        if neg:
            s += "；不要" + "、".join(neg)
        if self.keywords:
            s += "；偏好" + "、".join(self.keywords[:6])
        return s

    def as_dict(self) -> dict:
        return asdict(self)


def _rule_axes(text: str, cfg: dict) -> tuple[dict[str, float], list[str]]:
    axes: dict[str, float] = {}
    used: list[str] = []
    neg = cfg["negation_tokens"]
    for ax, syns in cfg["preference_synonyms"].items():
        best = 0.0
        for s in syns:
            start = 0
            while True:
                i = text.find(s, start)
                if i < 0:
                    break
                start = i + len(s)
                window = text[max(0, i - 5):i]
                builtin_neg = any(t in s for t in ["不", "别", "少", "忌", "讨厌", "无", "拒绝", "不要"])
                is_neg = builtin_neg or any(t in window for t in neg)
                mag = 3.0 if any(t in s for t in ["微", "少", "清淡", "低糖"]) else 5.0
                val = -mag if is_neg else mag
                if abs(val) > abs(best):
                    best = val
                if s not in used:
                    used.append(s)
        axes[ax] = best
    return axes, used


def _rule_budget(text: str) -> float | None:
    if any(k in text for k in ["不限预算", "不看价格", "预算不限"]):
        return None
    patterns = [
        r"(?:预算|人均|不超过|以内|控制在|别超过|少于|低于)\D{0,6}(\d+(?:\.\d+)?)\s*(?:元|块|块钱)?",
        r"(\d+(?:\.\d+)?)\s*(?:元|块)\s*(?:以内|以下|之内|搞定)",
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            return float(m.group(1))
    return None


def _llm_parse(text: str, cfg: dict, llm: OpenSourceLLM) -> Preference | None:
    allowed_words = sorted({w for ws in cfg["preference_synonyms"].values() for w in ws})
    prompt = PROMPT_TMPL.format(
        axes=", ".join(cfg["taste_axes"]),
        labels=json.dumps(cfg["taste_axis_labels"], ensure_ascii=False),
        allowed_words="、".join(allowed_words),
        text=text,
    )
    out = llm.generate(prompt, system=SYSTEM, json_mode=True)
    obj = parse_json_loose(out)
    if not isinstance(obj, dict):
        return None
    raw_axes = obj.get("axes") or {}
    axes: dict[str, float] = {}
    oos: list[str] = []
    for k, v in raw_axes.items():
        if k not in cfg["taste_axes"]:
            oos.append(f"axis:{k}")
            continue
        try:
            axes[k] = max(-5.0, min(5.0, float(v)))
        except (TypeError, ValueError):
            oos.append(f"value:{k}={v}")
    for a in cfg["taste_axes"]:
        axes.setdefault(a, 0.0)
    words = [w for w in (obj.get("keywords") or []) if w in allowed_words]
    oos += [f"word:{w}" for w in (obj.get("keywords") or []) if w not in allowed_words]
    budget = obj.get("budget")
    try:
        budget = float(budget) if budget is not None else _rule_budget(text)
    except (TypeError, ValueError):
        budget = _rule_budget(text)
    return Preference(raw=text, axes=axes, budget=budget, keywords=words,
                      backend=f"llm:{llm.model}", out_of_schema=oos)


def parse_preference(text: str, cfg: dict | None = None, llm: OpenSourceLLM | None = None) -> Preference:
    cfg = cfg or CFG
    if llm is None:
        llm = OpenSourceLLM()
    if llm.available:
        got = _llm_parse(text, cfg, llm)
        if got:
            # L1 闸门：LLM 全 0 或严重越界时，回退规则结果并留痕
            if any(v != 0 for v in got.axes.values()):
                return got
            got.out_of_schema.append("empty_axes→rule_fallback")
            r_axes, r_words = _rule_axes(text, cfg)
            got.axes, got.keywords, got.backend = r_axes, r_words, "llm-empty→rules"
            return got
    axes, words = _rule_axes(text, cfg)
    return Preference(raw=text, axes=axes, budget=_rule_budget(text) or cfg["default_budget"],
                      keywords=words, backend="rules(llm unavailable)")
