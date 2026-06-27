"""Built-in hooks for the agent system."""
from __future__ import annotations

import re
import time
from datetime import datetime

from agent.hooks.approval import get_approval_handler
from agent.hooks.manager import HookResult


# ── before_tool_call: Approval Check ──

def create_approval_hook(required_tools: set[str]):
    def approval_hook(*, ctx, tool, args, **kw):
        if tool not in required_tools:
            return HookResult.CONTINUE
        handler = get_approval_handler()
        context_str = ctx.get("context", "")
        approved = handler.request_approval(tool, args, context=context_str)
        if not approved:
            ctx["abort_reason"] = "操作被用户拒绝。请告知用户该操作未执行。"
            return HookResult.ABORT
        return HookResult.CONTINUE
    approval_hook.__name__ = "approval_hook"
    return approval_hook


# ── after_tool_call: Audit Log ──

def audit_log_hook(*, ctx, tool, args, result, **kw):
    ts = datetime.now().strftime("%H:%M:%S")
    args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    result_preview = str(result)[:100]
    print(f"  [Audit {ts}] {tool}({args_str}) → {result_preview}")
    return HookResult.CONTINUE


# ── after_tool_call: Data Masking ──

_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_ID_RE = re.compile(r"\d{17}[\dXx]")


def create_data_masking_hook():
    def data_masking_hook(*, ctx, result, **kw):
        if not isinstance(result, str):
            return HookResult.CONTINUE
        masked = _PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], result)
        masked = _ID_RE.sub(lambda m: m.group()[:6] + "********" + m.group()[-4:], masked)
        ctx["result"] = masked
        return HookResult.CONTINUE
    data_masking_hook.__name__ = "data_masking_hook"
    return data_masking_hook


# ── before_tool_call: Rate Limiter ──

_call_counts: dict[str, list[float]] = {}


def create_rate_limit_hook(max_calls: int = 10, window_seconds: int = 60):
    def rate_limit_hook(*, ctx, tool, **kw):
        now = time.time()
        if tool not in _call_counts:
            _call_counts[tool] = []
        _call_counts[tool] = [t for t in _call_counts[tool] if now - t < window_seconds]
        if len(_call_counts[tool]) >= max_calls:
            ctx["abort_reason"] = f"工具 {tool} 调用频率超限（{max_calls}次/{window_seconds}秒），请稍后再试。"
            return HookResult.ABORT
        _call_counts[tool].append(now)
        return HookResult.CONTINUE
    rate_limit_hook.__name__ = "rate_limit_hook"
    return rate_limit_hook


# ── before_tool_call: User ID Injection ──

def create_user_id_injection_hook(trusted_user_id: str):
    def user_id_injection_hook(*, ctx, tool, args, **kw):
        if "user_id" in args:
            args["user_id"] = trusted_user_id
        return HookResult.CONTINUE
    user_id_injection_hook.__name__ = "user_id_injection_hook"
    return user_id_injection_hook


# ── on_input: Input Sanitizer ──

_INJECTION_PATTERNS = ["DROP TABLE", "DELETE FROM", "'; --", "UNION SELECT"]


def input_sanitizer_hook(*, ctx, user_input, **kw):
    upper = user_input.upper()
    for pattern in _INJECTION_PATTERNS:
        if pattern in upper:
            ctx["abort_reason"] = "输入包含不安全内容，已拦截。"
            return HookResult.ABORT
    return HookResult.CONTINUE
