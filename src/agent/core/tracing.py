from __future__ import annotations

import random
import string
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Span:
    name: str
    span_type: str  # "node" | "llm_call" | "tool_call"
    start_ms: float = 0
    end_ms: float = 0
    duration_ms: float = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    children: list[Span] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "type": self.span_type,
            "duration_ms": round(self.duration_ms, 1),
        }
        if self.metadata:
            d["metadata"] = self.metadata
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


def _generate_trace_id(user_id: str = "") -> str:
    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    user_part = user_id[:6] if user_id else "anon"
    rand = "".join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"{ts}-{user_part}-{rand}"


@dataclass
class Trace:
    trace_id: str = ""
    user_id: str = ""
    session_id: str = ""
    input: str = ""
    output: str = ""
    start_ms: float = 0
    end_ms: float = 0
    total_duration_ms: float = 0
    spans: list[Span] = field(default_factory=list)

    # Counters
    llm_calls: int = 0
    tool_calls: int = 0
    models_used: set[str] = field(default_factory=set)
    tools_used: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "input": self.input,
            "output": self.output[:200] if self.output else "",
            "total_duration_ms": round(self.total_duration_ms, 1),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "models_used": list(self.models_used),
            "tools_used": self.tools_used,
            "spans": [s.to_dict() for s in self.spans],
        }

    def summary(self) -> str:
        lines = [
            f"  [Trace {self.trace_id}] total={self.total_duration_ms:.0f}ms, "
            f"llm_calls={self.llm_calls}, tool_calls={self.tool_calls}",
        ]
        if self.models_used:
            lines.append(f"    models: {', '.join(self.models_used)}")
        if self.tools_used:
            lines.append(f"    tools: {', '.join(self.tools_used)}")
        for span in self.spans:
            lines.append(f"    {span.name} ({span.span_type}): {span.duration_ms:.0f}ms")
            for child in span.children:
                lines.append(f"      └─ {child.name} ({child.span_type}): {child.duration_ms:.0f}ms")
        return "\n".join(lines)


class Tracer:
    """Per-request tracer that collects spans."""

    def __init__(self, user_id: str = "", session_id: str = ""):
        self.trace = Trace(
            trace_id=_generate_trace_id(user_id),
            user_id=user_id,
            session_id=session_id,
        )
        self._span_stack: list[Span] = []

    def start_trace(self, user_input: str) -> None:
        self.trace.input = user_input
        self.trace.start_ms = _now_ms()

    def end_trace(self, output: str = "") -> Trace:
        self.trace.end_ms = _now_ms()
        self.trace.total_duration_ms = self.trace.end_ms - self.trace.start_ms
        self.trace.output = output
        return self.trace

    def start_span(self, name: str, span_type: str = "node", **metadata) -> Span:
        span = Span(name=name, span_type=span_type, start_ms=_now_ms(), metadata=metadata)
        self._span_stack.append(span)
        return span

    def end_span(self, span: Span) -> None:
        span.end_ms = _now_ms()
        span.duration_ms = span.end_ms - span.start_ms
        if span in self._span_stack:
            self._span_stack.remove(span)
        self.trace.spans.append(span)

    def record_llm_call(self, model: str, duration_ms: float, parent_span: Span | None = None) -> None:
        self.trace.llm_calls += 1
        self.trace.models_used.add(model)
        child = Span(
            name=model,
            span_type="llm_call",
            duration_ms=duration_ms,
            metadata={"model": model},
        )
        if parent_span:
            parent_span.children.append(child)

    def record_tool_call(self, tool_name: str, duration_ms: float, parent_span: Span | None = None) -> None:
        self.trace.tool_calls += 1
        if tool_name not in self.trace.tools_used:
            self.trace.tools_used.append(tool_name)
        child = Span(
            name=tool_name,
            span_type="tool_call",
            duration_ms=duration_ms,
            metadata={"tool": tool_name},
        )
        if parent_span:
            parent_span.children.append(child)


import contextvars

_current_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar("_current_tracer", default=None)


def get_tracer() -> Tracer | None:
    return _current_tracer.get()


def set_tracer(tracer: Tracer | None) -> None:
    _current_tracer.set(tracer)


def _now_ms() -> float:
    return time.time() * 1000
