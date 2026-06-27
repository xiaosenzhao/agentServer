from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ToolMeta:
    name: str
    description: str = ""
    requires_approval: bool = False


@dataclass
class Skill:
    name: str
    version: str = "0.0.1"
    description: str = ""
    author: str = ""
    tools_meta: list[ToolMeta] = field(default_factory=list)
    prompt: str = ""
    path: Path | None = None
    _tools: list | None = field(default=None, repr=False)

    @classmethod
    def from_dir(cls, skill_dir: Path) -> Skill:
        manifest_path = skill_dir / "skill.yaml"
        if not manifest_path.exists():
            raise FileNotFoundError(f"skill.yaml not found in {skill_dir}")

        with open(manifest_path) as f:
            raw = yaml.safe_load(f) or {}

        tools_meta = []
        for t in raw.get("tools", []):
            tools_meta.append(ToolMeta(
                name=t["name"],
                description=t.get("description", ""),
                requires_approval=t.get("requires_approval", False),
            ))

        prompt = raw.get("prompt", "")
        prompt_file = skill_dir / "prompt.txt"
        if not prompt and prompt_file.exists():
            prompt = prompt_file.read_text(encoding="utf-8")

        return cls(
            name=raw.get("name", skill_dir.name),
            version=str(raw.get("version", "0.0.1")),
            description=raw.get("description", ""),
            author=raw.get("author", ""),
            tools_meta=tools_meta,
            prompt=prompt,
            path=skill_dir,
        )

    def load_tools(self) -> list:
        if self._tools is not None:
            return self._tools

        if self.path is None:
            self._tools = []
            return self._tools

        tools_file = self.path / "tools.py"
        if not tools_file.exists():
            self._tools = []
            return self._tools

        module_name = f"skill_{self.name}_tools"
        spec = importlib.util.spec_from_file_location(module_name, tools_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        loaded = []
        tool_names = {t.name for t in self.tools_meta}
        for attr_name in dir(module):
            obj = getattr(module, attr_name)
            if hasattr(obj, "name") and hasattr(obj, "invoke") and obj.name in tool_names:
                loaded.append(obj)

        self._tools = loaded
        return self._tools

    @property
    def approval_tools(self) -> list[str]:
        return [t.name for t in self.tools_meta if t.requires_approval]

    def content_hash(self) -> str:
        if self.path is None:
            return ""
        from agent.skills.security import compute_skill_hash
        return compute_skill_hash(self.path)
