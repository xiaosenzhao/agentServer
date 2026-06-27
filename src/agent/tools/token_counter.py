"""Token counting utilities.

Offline tool — not wired into the agent pipeline.
Use for debugging, cost estimation, and context window analysis.

Usage:
    from agent.tools.token_counter import TokenCounter

    tc = TokenCounter("gpt-4o-mini")
    tc.count("查询上周北京的投放ROI")          # → 单条文本
    tc.count_messages(state["messages"])       # → LangChain 消息列表
    tc.estimate_cost(state["messages"])        # → 费用估算
    tc.report(state["messages"])               # → 打印详细报告
"""
from __future__ import annotations

from dataclasses import dataclass

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

_MODEL_COST_PER_1K = {
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4.1": {"input": 0.002, "output": 0.008},
    "gpt-4.1-mini": {"input": 0.0004, "output": 0.0016},
    "gpt-4.1-nano": {"input": 0.0001, "output": 0.0004},
    "deepseek-chat": {"input": 0.00014, "output": 0.00028},
}

_ROLE_MAP = {
    HumanMessage: "user",
    AIMessage: "assistant",
    SystemMessage: "system",
    ToolMessage: "tool",
}


@dataclass
class TokenStats:
    total: int = 0
    by_role: dict[str, int] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    message_count: int = 0
    avg_per_message: float = 0.0
    estimated_cost_usd: float = 0.0


class TokenCounter:

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        try:
            self._enc = tiktoken.encoding_for_model(model)
        except KeyError:
            self._enc = tiktoken.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if isinstance(text, list):
            return sum(
                self.count(p.get("text", ""))
                for p in text
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return len(self._enc.encode(text))

    def count_message(self, msg) -> int:
        overhead = 4
        content = msg.content
        if isinstance(content, str):
            tokens = self.count(content)
        elif isinstance(content, list):
            tokens = self.count(content)
        else:
            tokens = self.count(str(content))

        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tokens += self.count(tc.get("name", ""))
                tokens += self.count(str(tc.get("args", {})))

        return tokens + overhead

    def count_messages(self, messages: list) -> TokenStats:
        by_role: dict[str, int] = {}
        total = 0
        input_tokens = 0
        output_tokens = 0

        for msg in messages:
            n = self.count_message(msg)
            total += n

            role = _ROLE_MAP.get(type(msg), "unknown")
            by_role[role] = by_role.get(role, 0) + n

            if isinstance(msg, AIMessage):
                output_tokens += n
            else:
                input_tokens += n

        cost = self._estimate_cost(input_tokens, output_tokens)

        return TokenStats(
            total=total,
            by_role=by_role,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            message_count=len(messages),
            avg_per_message=total / len(messages) if messages else 0,
            estimated_cost_usd=cost,
        )

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        rates = _MODEL_COST_PER_1K.get(self.model)
        if not rates:
            return 0.0
        return (input_tokens / 1000) * rates["input"] + (output_tokens / 1000) * rates["output"]

    def report(self, messages: list) -> str:
        stats = self.count_messages(messages)
        lines = [
            f"Token Report (model: {self.model})",
            f"{'─' * 40}",
            f"Messages:    {stats.message_count}",
            f"Total:       {stats.total} tokens",
            f"  Input:     {stats.input_tokens} (user + system + tool)",
            f"  Output:    {stats.output_tokens} (assistant)",
            f"  Avg/msg:   {stats.avg_per_message:.1f}",
            f"By role:",
        ]
        for role, n in sorted((stats.by_role or {}).items()):
            lines.append(f"  {role:10s}  {n:>6d} tokens")

        if stats.estimated_cost_usd > 0:
            lines.append(f"{'─' * 40}")
            lines.append(f"Est. cost:   ${stats.estimated_cost_usd:.6f}")

        return "\n".join(lines)

    def compare_languages(self, zh_text: str, en_text: str) -> str:
        zh_tokens = self.count(zh_text)
        en_tokens = self.count(en_text)
        ratio = zh_tokens / en_tokens if en_tokens else 0
        return (
            f"Chinese: {len(zh_text)} chars → {zh_tokens} tokens\n"
            f"English: {len(en_text)} chars → {en_tokens} tokens\n"
            f"Ratio:   {ratio:.2f}x (Chinese / English)"
        )
