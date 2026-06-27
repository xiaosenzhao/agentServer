from __future__ import annotations

from enum import Enum
from typing import Any, Callable


class HookResult(Enum):
    CONTINUE = "continue"
    ABORT = "abort"


HOOK_EVENTS = [
    "on_input",
    "before_route",
    "after_route",
    "before_tool_call",
    "after_tool_call",
    "before_llm_call",
    "after_llm_call",
    "on_output",
    "on_error",
]

HookCallback = Callable[..., HookResult | None]


class HookManager:

    def __init__(self):
        self._hooks: dict[str, list[HookCallback]] = {e: [] for e in HOOK_EVENTS}

    def register(self, event: str, callback: HookCallback) -> None:
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event}. Valid: {HOOK_EVENTS}")
        self._hooks[event].append(callback)

    def trigger(self, event: str, **context) -> tuple[HookResult, dict]:
        """Trigger all hooks for an event.
        Returns (result, context). Hooks can modify context dict and return ABORT to stop.
        """
        if event not in self._hooks:
            return HookResult.CONTINUE, context

        for hook in self._hooks[event]:
            try:
                result = hook(ctx=context, **context)
                if result == HookResult.ABORT:
                    return HookResult.ABORT, context
            except Exception as e:
                context["hook_error"] = str(e)

        return HookResult.CONTINUE, context

    def list_hooks(self) -> dict[str, list[str]]:
        return {
            event: [h.__name__ for h in hooks]
            for event, hooks in self._hooks.items()
            if hooks
        }
