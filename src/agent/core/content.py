"""Rich content part types for agent responses.

All content emitted by the agent (replies, stream events) uses these types.
Clients render each type differently (markdown, tables, code blocks, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ContentPart:
    type: str

    # text / thinking / error
    text: str | None = None

    # image_url
    url: str | None = None

    # code
    language: str | None = None
    code: str | None = None

    # table
    headers: list[str] | None = None
    rows: list[list[str]] | None = None
    caption: str | None = None

    # tool_use
    tool: str | None = None
    args: dict | None = None
    result: str | None = None
    success: bool | None = None

    # choices
    question: str | None = None
    options: list[str] | None = None
    multi_select: bool = False
    allow_custom: bool = False

    # confirm
    confirm_label: str | None = None
    reject_label: str | None = None

    # progress
    label: str | None = None
    current: int | None = None
    total: int | None = None

    # citation
    source: str | None = None
    content: str | None = None

    def to_dict(self) -> dict:
        d = {"type": self.type}
        for k, v in self.__dict__.items():
            if k == "type" or v is None or v is False:
                continue
            if k == "multi_select" and not v:
                continue
            if k == "allow_custom" and not v:
                continue
            d[k] = v
        return d


# ── Builder functions ──

def text(t: str) -> ContentPart:
    return ContentPart(type="text", text=t)


def image(url: str) -> ContentPart:
    return ContentPart(type="image_url", url=url)


def code(source: str, language: str = "") -> ContentPart:
    return ContentPart(type="code", code=source, language=language)


def table(headers: list[str], rows: list[list[str]], caption: str = "") -> ContentPart:
    return ContentPart(type="table", headers=headers, rows=rows, caption=caption or None)


def thinking(t: str) -> ContentPart:
    return ContentPart(type="thinking", text=t)


def tool_use(name: str, args: dict, result: str = "", success: bool = True) -> ContentPart:
    return ContentPart(type="tool_use", tool=name, args=args, result=result, success=success)


def error(message: str) -> ContentPart:
    return ContentPart(type="error", text=message)


def choices(question: str, options: list[str], multi_select: bool = False, allow_custom: bool = False) -> ContentPart:
    return ContentPart(type="choices", question=question, options=options, multi_select=multi_select, allow_custom=allow_custom)


def confirm(question: str, confirm_label: str = "确认", reject_label: str = "取消") -> ContentPart:
    return ContentPart(type="confirm", question=question, confirm_label=confirm_label, reject_label=reject_label)


def progress(label: str, current: int, total: int) -> ContentPart:
    return ContentPart(type="progress", label=label, current=current, total=total)


def citation(source: str, content: str) -> ContentPart:
    return ContentPart(type="citation", source=source, content=content)
