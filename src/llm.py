"""开源大模型接入层（Ollama / Qwen 等开放权重模型，OpenAI 兼容接口亦可）。

关键约束：
- 模型不可用时返回 None，由 taste_parser 走规则降级，绝不"编造"一条 LLM 输出；
- 所有调用记录 backend / model / available，写入实验结果，保证对照实验可审计；
- 默认 qwen2.5:3b-instruct（Apache-2.0 开放权重），可通过环境变量覆盖。
"""
from __future__ import annotations

import json
import os

import requests


class OpenSourceLLM:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int = 6):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or "qwen2.5:3b-instruct"
        self.timeout = timeout
        self._available: bool | None = None

    @property
    def available(self) -> bool:
        if self._available is None:
            try:
                r = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout)
                self._available = r.ok
            except Exception:
                self._available = False
        return self._available

    def generate(self, prompt: str, system: str = "", json_mode: bool = False) -> str | None:
        if not self.available:
            return None
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 512},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout * 5)
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            print(f"[llm] 调用失败，走规则降级：{type(e).__name__}")
            return None

    def describe(self) -> dict:
        return {"backend": "ollama/openai-compatible", "model": self.model,
                "available": self.available, "base_url": self.base_url,
                "license": "Qwen2.5 开放权重 (Apache-2.0)"}


def parse_json_loose(text: str | None) -> dict | None:
    """从模型输出中稳健抽取 JSON（允许 ```json 代码块或前后解释文字）。"""
    if not text:
        return None
    t = text.strip().replace("```json", "").replace("```", "")
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
