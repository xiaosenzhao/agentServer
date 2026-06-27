from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agent.config import AppConfig, ContextConfig, LLMConfig, WorkerConfig
from agent.core.prompts import PromptManager
from agent.hooks.manager import HookManager
from agent.memory.base import MemoryStore
from agent.tools.registry import ToolRegistry
from agent.tools.result import ToolResult


class MockLLM:
    """Fake LLM that returns preconfigured responses."""

    def __init__(self, responses: list[str] | None = None):
        self._responses = responses or ["mock response"]
        self._call_count = 0
        self.model_name = "mock-model"

    def invoke(self, messages, **kwargs) -> AIMessage:
        response = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return AIMessage(content=response)

    def bind_tools(self, tools):
        return self


class MockStore(MemoryStore):
    """In-memory store for testing."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._memories: dict[str, list[dict]] = {}

    def save_session(self, user_id, session_id, messages, summary, turn_count):
        key = f"{user_id}:{session_id}"
        self._sessions[key] = {
            "messages": messages, "summary": summary, "turn_count": turn_count,
        }

    def load_session(self, user_id, session_id):
        key = f"{user_id}:{session_id}"
        return self._sessions.get(key, {"messages": [], "summary": "", "turn_count": 0})

    def list_sessions(self, user_id):
        return [
            {"session_id": k.split(":", 1)[1], "turn_count": v["turn_count"]}
            for k, v in self._sessions.items()
            if k.startswith(f"{user_id}:")
        ]

    def delete_session(self, user_id, session_id):
        key = f"{user_id}:{session_id}"
        return self._sessions.pop(key, None) is not None

    def save_memory(self, user_id, content, metadata=None):
        self._memories.setdefault(user_id, [])
        mem_id = f"mem_{len(self._memories[user_id])}"
        self._memories[user_id].append({
            "id": mem_id, "content": content, "metadata": metadata or {},
        })
        return mem_id

    def search_memory(self, user_id, query, top_k=5):
        return self._memories.get(user_id, [])[:top_k]

    def load_all_memories(self, user_id):
        return self._memories.get(user_id, [])


@tool
def mock_tool_a(query: str) -> str:
    """Mock tool A for testing."""
    return ToolResult.ok(f"result_a: {query}").serialize()


@tool
def mock_tool_b(query: str) -> str:
    """Mock tool B for testing."""
    return ToolResult.ok(f"result_b: {query}").serialize()


@tool
def mock_failing_tool(query: str) -> str:
    """Mock tool that always fails."""
    return ToolResult.fail(f"mock error: {query}").serialize()


@pytest.fixture
def mock_llm():
    return MockLLM()


@pytest.fixture
def mock_store():
    return MockStore()


@pytest.fixture
def test_config():
    return AppConfig(
        llm=LLMConfig(provider="openai", model="mock-model"),
        context=ContextConfig(window_size=3, max_summary_tokens=100),
    )


@pytest.fixture
def tool_registry():
    reg = ToolRegistry()
    reg.register(mock_tool_a, domain="test")
    reg.register(mock_tool_b, domain="test")
    reg.register(mock_failing_tool, domain="test")
    return reg


@pytest.fixture
def hook_manager():
    return HookManager()


@pytest.fixture
def prompt_manager(tmp_path):
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test_prompt.yaml").write_text(
        'version: "1.0"\ndescription: "test"\ntemplate: "Hello {{name}}"\n'
    )
    return PromptManager(prompts_dir)
