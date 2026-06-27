from __future__ import annotations

import json
from abc import ABC, abstractmethod

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)


class MemoryStore(ABC):
    """Abstract base class for persistent memory storage."""

    # ── Session storage (working memory + summary) ──

    @abstractmethod
    def save_session(
        self,
        user_id: str,
        session_id: str,
        messages: list,
        summary: str,
        turn_count: int,
    ) -> None:
        ...

    @abstractmethod
    def load_session(self, user_id: str, session_id: str) -> dict:
        """Returns {"messages": list, "summary": str, "turn_count": int}"""
        ...

    @abstractmethod
    def list_sessions(self, user_id: str) -> list[dict]:
        """Returns list of {"session_id": str, "turn_count": int} for a user."""
        ...

    @abstractmethod
    def delete_session(self, user_id: str, session_id: str) -> bool:
        ...

    # ── Long-term memory (per user, shared across sessions) ──

    @abstractmethod
    def save_memory(
        self,
        user_id: str,
        content: str,
        metadata: dict | None = None,
    ) -> str:
        ...

    @abstractmethod
    def search_memory(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        ...

    @abstractmethod
    def load_all_memories(self, user_id: str) -> list[dict]:
        ...


EMPTY_SESSION = {"messages": [], "summary": "", "turn_count": 0}


def serialize_messages(messages: list) -> str:
    return json.dumps(messages_to_dict(messages), ensure_ascii=False)


def deserialize_messages(data: str) -> list:
    raw = json.loads(data)
    return messages_from_dict(raw)
