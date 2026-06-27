from __future__ import annotations

from langchain_core.tools import BaseTool


class ToolRegistry:
    """Centralized tool registry with domain grouping."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}
        self._domains: dict[str, list[str]] = {}

    def register(self, tool: BaseTool, domain: str | None = None) -> None:
        self._tools[tool.name] = tool
        if domain:
            self._domains.setdefault(domain, [])
            if tool.name not in self._domains[domain]:
                self._domains[domain].append(tool.name)

    def register_many(self, tools: list[BaseTool], domain: str | None = None) -> None:
        for t in tools:
            self.register(t, domain)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def get_by_names(self, names: list[str]) -> list[BaseTool]:
        return [self._tools[n] for n in names if n in self._tools]

    def get_domain_tools(self, domain: str) -> list[BaseTool]:
        names = self._domains.get(domain, [])
        return self.get_by_names(names)

    def get_domain_names(self, domain: str) -> list[str]:
        return list(self._domains.get(domain, []))

    def all_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def all_names(self) -> list[str]:
        return list(self._tools.keys())

    def descriptions(self) -> str:
        lines = []
        for name, tool in self._tools.items():
            desc = tool.description if hasattr(tool, "description") else ""
            if len(desc) > 80:
                desc = desc[:80] + "..."
            lines.append(f"- `{name}`: {desc}")
        return "\n".join(lines)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
