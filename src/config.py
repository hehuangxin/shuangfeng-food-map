"""全局配置与路径。所有路径相对仓库根目录，保证可复现。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "default.json"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROVENANCE_DIR = ROOT / "data" / "provenance"
WEB_DIR = ROOT / "web"
EXPERIMENTS_DIR = ROOT / "experiments"
CACHE_DIR = ROOT / ".cache"


def load_config(path: Path | str | None = None) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


CFG = load_config()

# 一手 / 可信来源白名单（用于 verified 字段与幻觉闸门）
TRUSTED_SOURCE_PREFIXES = (
    "S-GOV", "S-TMAP", "S-XHS", "S-HNRB", "S-REDNET", "S-NEWS",
    "S-CTRIP", "S-DP", "S-360", "S-GOV-03",
)

CULTURE_CATEGORIES = {"文化地标", "行业协会"}
NON_FOOD_CATEGORIES = {"文化地标", "行业协会", "疑似幻觉", "越界样本"}
