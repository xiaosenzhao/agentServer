from __future__ import annotations

import random
import string
from abc import ABC, abstractmethod


class ApprovalHandler(ABC):
    """Abstract base class for human-in-the-loop approval."""

    @abstractmethod
    def request_approval(self, tool_name: str, args: dict, context: str = "") -> bool:
        """Request human approval before executing a tool.
        Returns True if approved, False if rejected."""
        ...


class AutoApproveHandler(ApprovalHandler):
    """Always approves — used when no approval is configured."""

    def request_approval(self, tool_name: str, args: dict, context: str = "") -> bool:
        return True


def _generate_confirm_code() -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=4))


class CLIApprovalHandler(ApprovalHandler):
    """Asks for approval via terminal input with a unique confirmation code."""

    def request_approval(self, tool_name: str, args: dict, context: str = "") -> bool:
        code = _generate_confirm_code()
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())

        print()
        print("  ┌─────────────────────────────────────────────┐")
        print("  │           ⚠  APPROVAL REQUIRED              │")
        print("  ├─────────────────────────────────────────────┤")
        print(f"  │  Tool:    {tool_name}")
        for k, v in args.items():
            v_str = repr(v)
            if len(v_str) > 40:
                v_str = v_str[:40] + "..."
            print(f"  │  {k}: {v_str}")
        if context:
            print(f"  │  Context: {context}")
        print("  ├─────────────────────────────────────────────┤")
        print(f"  │  Type [{code}] to confirm, anything else to reject")
        print("  └─────────────────────────────────────────────┘")

        try:
            answer = input("  Confirm> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("  → Rejected (interrupted)")
            return False

        approved = answer == code
        if approved:
            print("  → Approved ✓")
        else:
            print("  → Rejected ✗")
        return approved


_current_handler: ApprovalHandler = AutoApproveHandler()


def set_approval_handler(handler: ApprovalHandler) -> None:
    global _current_handler
    _current_handler = handler


def get_approval_handler() -> ApprovalHandler:
    return _current_handler
