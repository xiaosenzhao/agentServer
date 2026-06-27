from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from agent.config import ContextConfig
from agent.core.prompts import PromptManager
from agent.memory.base import MemoryStore

_FALLBACK_SUMMARIZE_PROMPT = """请将以下对话历史压缩为简洁的摘要。保留：
1. 用户的核心意图和关注点
2. 已确认的数据、结论、决策
3. 未解决的问题
4. 关键的业务上下文（投放计划名、指标数值等）

丢弃：寒暄、重复内容、工具调用的中间过程（只保留最终结论）。

{existing_part}

需要压缩的新对话内容：
{old_messages}

请输出更新后的摘要（不超过{max_tokens}字）："""


class ContextManager:

    def __init__(self, config: ContextConfig, system_prompt: str, store: MemoryStore,
                 prompt_manager: PromptManager | None = None):
        self.config = config
        self.system_prompt = system_prompt.strip()
        self.store = store
        self._summarize_prompt = (
            prompt_manager.get("summarize", _FALLBACK_SUMMARIZE_PROMPT)
            if prompt_manager else _FALLBACK_SUMMARIZE_PROMPT
        )

    # ── 组装发给 LLM 的 messages ──

    def prepare_messages(self, messages: list, summary: str, user_id: str = "") -> list:
        result: list[BaseMessage] = []

        if self.system_prompt:
            result.append(SystemMessage(content=self.system_prompt))

        if summary:
            result.append(SystemMessage(
                content=f"以下是之前对话的摘要，供你参考：\n\n{summary}"
            ))

        if user_id and messages:
            last_human = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                None,
            )
            if last_human:
                memories = self.store.search_memory(
                    user_id, last_human, top_k=self.config.memory_top_k,
                )
                if memories:
                    mem_text = "\n".join(f"- {m['content']}" for m in memories)
                    result.append(SystemMessage(
                        content=f"以下是关于该用户的历史记忆，可能与当前请求相关：\n\n{mem_text}"
                    ))

        recent = self._get_recent_messages(messages)
        result.extend(recent)

        return result

    def _get_recent_messages(self, messages: list) -> list:
        turns = self._split_into_turns(messages)
        if len(turns) <= self.config.window_size:
            return messages

        keep_turns = turns[-self.config.window_size:]
        result: list = []
        for turn in keep_turns:
            result.extend(turn)
        return result

    @staticmethod
    def _split_into_turns(messages: list) -> list[list]:
        turns: list[list] = []
        current_turn: list = []
        for msg in messages:
            if isinstance(msg, HumanMessage) and current_turn:
                turns.append(current_turn)
                current_turn = []
            current_turn.append(msg)
        if current_turn:
            turns.append(current_turn)
        return turns

    # ── 对话摘要 ──

    def needs_summary(self, messages: list) -> bool:
        turns = self._split_into_turns(messages)
        return len(turns) > self.config.window_size

    def summarize(self, messages: list, summary: str, llm: BaseChatModel) -> tuple[str, list]:
        turns = self._split_into_turns(messages)
        if len(turns) <= self.config.window_size:
            return summary, messages

        old_turns = turns[:-self.config.window_size]
        keep_turns = turns[-self.config.window_size:]

        old_msgs: list = []
        for turn in old_turns:
            old_msgs.extend(turn)

        old_text = self._messages_to_text(old_msgs)

        existing_part = ""
        if summary:
            existing_part = f"已有摘要（请在此基础上更新）：\n{summary}\n"

        prompt = self._summarize_prompt.format(
            existing_part=existing_part,
            old_messages=old_text,
            max_tokens=self.config.max_summary_tokens,
        )

        response = llm.invoke([HumanMessage(content=prompt)])
        new_summary = response.content

        remaining: list = []
        for turn in keep_turns:
            remaining.extend(turn)

        return new_summary, remaining

    @staticmethod
    def _extract_msg_text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                p.get("text", "") for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return str(content)

    @classmethod
    def _messages_to_text(cls, messages: list) -> str:
        lines = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                text = cls._extract_msg_text(msg.content)
                has_images = isinstance(msg.content, list) and any(
                    p.get("type") == "image_url" for p in msg.content if isinstance(p, dict)
                )
                suffix = " [附图片]" if has_images else ""
                lines.append(f"用户: {text}{suffix}")
            elif isinstance(msg, AIMessage):
                if msg.content:
                    lines.append(f"助手: {msg.content}")
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        lines.append(f"助手调用工具: {tc['name']}({tc['args']})")
            elif hasattr(msg, "content"):
                lines.append(f"工具结果: {msg.content[:200]}")
        return "\n".join(lines)
