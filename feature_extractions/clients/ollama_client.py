from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import requests


def extract_json_object(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return raw[start : end + 1]


@dataclass(frozen=True)
class OllamaConfig:
    host: str = "http://localhost:11434"
    model: str = "gemma3:12b"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repeat_penalty: float = 1.0
    num_predict: int = 5000
    timeout_sec: int = 300


class OllamaClient:
    def __init__(self, cfg: OllamaConfig, cache_dir: Optional[str] = None):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_num_predict(self, num_predict: Optional[int]) -> int:
        requested = int(num_predict) if num_predict is not None else int(self.cfg.num_predict)
        # Treat cfg.num_predict as a floor so CLI config can raise budgets globally.
        return max(1, max(requested, int(self.cfg.num_predict)))

    def _cache_key(self, prompt: str, num_predict: int) -> str:
        payload = {
            "host": self.cfg.host.rstrip("/"),
            "model": self.cfg.model,
            "options": {
                "temperature": self.cfg.temperature,
                "top_p": self.cfg.top_p,
                "top_k": self.cfg.top_k,
                "repeat_penalty": self.cfg.repeat_penalty,
                "num_predict": int(num_predict),
            },
            "prompt": prompt,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.txt"
        return path.read_text(encoding="utf-8") if path.exists() else None

    def _cache_put(self, key: str, raw: str) -> None:
        if not self.cache_dir:
            return
        path = self.cache_dir / f"{key}.txt"
        path.write_text(raw, encoding="utf-8")

    def tags(self) -> Dict[str, Any]:
        r = requests.get(f"{self.cfg.host.rstrip('/')}/api/tags", timeout=10)
        r.raise_for_status()
        return r.json()

    def list_models(self) -> Dict[str, Any]:
        """
        Return the full /api/tags payload so callers can choose a model.
        """
        return self.tags()

    def generate(self, prompt: str, *, num_predict: Optional[int] = None) -> str:
        effective_num_predict = self._resolve_num_predict(num_predict)
        key = self._cache_key(prompt, effective_num_predict)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        payload = {
            "model": self.cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.cfg.temperature,
                "top_p": self.cfg.top_p,
                "top_k": self.cfg.top_k,
                "repeat_penalty": self.cfg.repeat_penalty,
                "num_predict": effective_num_predict,
            },
        }

        r = requests.post(
            f"{self.cfg.host.rstrip('/')}/api/generate",
            json=payload,
            timeout=self.cfg.timeout_sec,
        )
        r.raise_for_status()
        raw = r.json().get("response", "")
        self._cache_put(key, raw)
        return raw
