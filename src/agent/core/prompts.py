from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class PromptManager:

    def __init__(self, prompts_dir: str | Path = "prompts"):
        self._prompts: dict[str, dict[str, Any]] = {}
        self._dir = Path(prompts_dir)
        if self._dir.exists():
            self._load_all()

    def _load_all(self) -> None:
        for f in self._dir.glob("*.yaml"):
            key = f.stem
            with open(f) as fh:
                data = yaml.safe_load(fh) or {}
            self._prompts[key] = data

    def get(self, key: str, fallback: str = "") -> str:
        entry = self._prompts.get(key)
        if entry:
            return entry.get("template", fallback)
        return fallback

    def render(self, key: str, fallback: str = "", **kwargs: str) -> str:
        template = self.get(key, fallback)
        for k, v in kwargs.items():
            template = template.replace(f"{{{{{k}}}}}", v)
        return template

    def version(self, key: str) -> str:
        entry = self._prompts.get(key)
        return entry.get("version", "0.0") if entry else "0.0"

    def list_prompts(self) -> dict[str, str]:
        return {k: v.get("version", "0.0") for k, v in self._prompts.items()}

    def has(self, key: str) -> bool:
        return key in self._prompts
