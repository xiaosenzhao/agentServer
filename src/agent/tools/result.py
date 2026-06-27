from __future__ import annotations

import json
from dataclasses import dataclass, field

_MARKER = "##TOOL_RESULT##"


@dataclass
class ToolResult:
    success: bool
    data: str = ""
    error: str = ""
    metadata: dict = field(default_factory=dict)

    @classmethod
    def ok(cls, data: str, **metadata) -> ToolResult:
        return cls(success=True, data=data, metadata=metadata)

    @classmethod
    def fail(cls, error: str, **metadata) -> ToolResult:
        return cls(success=False, error=error, metadata=metadata)

    def serialize(self) -> str:
        payload = {"success": self.success}
        if self.success:
            payload["data"] = self.data
        else:
            payload["error"] = self.error
        if self.metadata:
            payload["metadata"] = self.metadata
        return f"{_MARKER}{json.dumps(payload, ensure_ascii=False)}"

    @classmethod
    def parse(cls, raw: str) -> ToolResult:
        if isinstance(raw, str) and raw.startswith(_MARKER):
            try:
                obj = json.loads(raw[len(_MARKER):])
                return cls(
                    success=obj.get("success", True),
                    data=obj.get("data", ""),
                    error=obj.get("error", ""),
                    metadata=obj.get("metadata", {}),
                )
            except (json.JSONDecodeError, KeyError):
                pass
        return cls(success=True, data=str(raw))

    @property
    def content(self) -> str:
        return self.data if self.success else self.error
