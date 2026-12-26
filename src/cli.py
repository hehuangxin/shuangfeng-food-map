"""命令行入口。

  python -m src.cli clean-data                      # 清洗/核验/脱敏
  python -m src.cli recommend --query "爱重辣酱香…" --budget 30 --topk 8
  python -m src.cli evaluate                        # 对照实验 + 消融 + 幻觉核验
  python -m src.cli verify                          # 只跑 14 条本地真实性断言
  python -m src.cli build-map                       # 生成 web/index.html
  python -m src.cli all                             # 全流程
"""
from __future__ import annotations

import argparse
import json

from .config import CFG
from . import data_clean, evaluate, hallucination, matcher
from .embedder import Embedder
from .llm import OpenSourceLLM
from .taste_parser import parse_preference


def cmd_clean(_):
    return data_clean.run()


def cmd_recommend(a):
    items = matcher.load_items()
    llm = OpenSourceLLM()
    pref = parse_preference(a.query, CFG, llm)
    if a.budget:
        pref.budget = a.budget
    out = matcher.recommend(items, pref, Embedder(), CFG, topk=a.topk)
    print(f"偏好解析后端: {pref.backend} | 嵌入后端: {out['embed_backend']} | 预算: {out['budget']}元")
    print(f"口味向量: {json.dumps(pref.axes, ensure_ascii=False)}")
    print("-" * 100)
    for i, r in enumerate(out["ranking"], 1):
        print(f"{i:>2}. {r['score']:.4f}  {r['name']}  [{r['town']}]  人均{r['price'] or '—'}元")
        print(f"     {r['why']}")
        print(f"     口味={r['taste_sim']} 语义={r['text_sim']} 性价比={r['value']} "
              f"风土={r['folk_score']} 来源={','.join(r['source_ids'])}")
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def cmd_evaluate(a):
    return evaluate.run(query=a.query, budget=a.budget)


def cmd_verify(_):
    items = matcher.load_items()
    q = hallucination.load_quarantine()
    r = hallucination.run_assertions(items, q, CFG)
    for x in r["assertions"]:
        print(f"[{'PASS' if x['passed'] else 'FAIL'}] {x['id']} ({x['type']}) {x['claim']}")
    print(f"通过率 {r['passed']}/{r['total']} = {r['pass_rate']}")
    return r


def cmd_build_map(_):
    from .build_map import run as build
    return build()


def cmd_all(a):
    data_clean.run(verbose=False)
    evaluate.run(query=a.query, budget=a.budget, verbose=True)
    cmd_build_map(a)
    print("全流程完成。")


def main():
    p = argparse.ArgumentParser(description="双峰县家乡美食地图 · 开源大模型 + 向量嵌入推荐")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("clean-data").set_defaults(func=cmd_clean)
    r = sub.add_parser("recommend")
    r.add_argument("--query", default=evaluate.DEFAULT_QUERY)
    r.add_argument("--budget", type=float, default=None)
    r.add_argument("--topk", type=int, default=8)
    r.add_argument("--json", default=None)
    r.set_defaults(func=cmd_recommend)
    e = sub.add_parser("evaluate")
    e.add_argument("--query", default=evaluate.DEFAULT_QUERY)
    e.add_argument("--budget", type=float, default=30.0)
    e.set_defaults(func=cmd_evaluate)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    sub.add_parser("build-map").set_defaults(func=cmd_build_map)
    a = sub.add_parser("all")
    a.add_argument("--query", default=evaluate.DEFAULT_QUERY)
    a.add_argument("--budget", type=float, default=30.0)
    a.set_defaults(func=cmd_all)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
