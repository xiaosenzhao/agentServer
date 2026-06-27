import json

from langchain_core.messages import HumanMessage

from agent.config import WorkerConfig
from agent.core.router import create_router, _build_worker_descriptions
from agent.tools.registry import ToolRegistry
from tests.conftest import MockLLM, mock_tool_a


class TestBuildWorkerDescriptions:

    def test_basic(self):
        workers = {
            "data": WorkerConfig(system_prompt="数据分析专家。"),
            "general": WorkerConfig(system_prompt="通用助手。"),
        }
        desc = _build_worker_descriptions(workers)
        assert "**data**" in desc
        assert "**general**" in desc

    def test_empty_prompt(self):
        workers = {"test": WorkerConfig()}
        desc = _build_worker_descriptions(workers)
        assert "test" in desc


class TestRouter:

    def _make_router(self, response_json: str):
        llm = MockLLM(responses=[response_json])
        workers = {
            "data": WorkerConfig(system_prompt="data expert"),
            "general": WorkerConfig(system_prompt="general"),
        }
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        return create_router(llm, workers, reg)

    def test_parse_valid_tasks(self):
        resp = json.dumps({
            "needs_plan": False,
            "tasks": [
                {"id": "t1", "type": "data", "query": "查询ROI", "tools": ["mock_tool_a"], "depends_on": []},
            ],
        })
        router = self._make_router(resp)

        state = {
            "messages": [HumanMessage(content="查询ROI")],
            "intents": {"intents": ["data_query"], "complexity": "simple", "summary": "ROI"},
        }
        result = router(state)

        assert len(result["sub_tasks"]) == 1
        assert result["sub_tasks"][0]["type"] == "data"
        assert result["needs_plan"] is False

    def test_invalid_worker_type_fallback(self):
        resp = json.dumps({
            "needs_plan": False,
            "tasks": [
                {"id": "t1", "type": "nonexistent", "query": "test", "tools": [], "depends_on": []},
            ],
        })
        router = self._make_router(resp)

        state = {
            "messages": [HumanMessage(content="test")],
            "intents": {"intents": ["general"], "complexity": "simple", "summary": "t"},
        }
        result = router(state)
        assert result["sub_tasks"][0]["type"] == "data"  # falls back to first worker

    def test_invalid_tool_filtered(self):
        resp = json.dumps({
            "needs_plan": False,
            "tasks": [
                {"id": "t1", "type": "data", "query": "test", "tools": ["mock_tool_a", "nonexistent_tool"], "depends_on": []},
            ],
        })
        router = self._make_router(resp)

        state = {
            "messages": [HumanMessage(content="test")],
            "intents": {"intents": ["data_query"], "complexity": "simple", "summary": "t"},
        }
        result = router(state)
        assert result["sub_tasks"][0]["tools"] == ["mock_tool_a"]

    def test_fallback_on_bad_json(self):
        router = self._make_router("not json at all")

        state = {
            "messages": [HumanMessage(content="hello")],
            "intents": {"intents": ["general"], "complexity": "simple", "summary": "hi"},
        }
        result = router(state)
        assert len(result["sub_tasks"]) == 1
        assert result["sub_tasks"][0]["query"] == "hello"

    def test_needs_plan_true(self):
        resp = json.dumps({
            "needs_plan": True,
            "tasks": [
                {"id": "t1", "type": "data", "query": "q1", "tools": [], "depends_on": []},
                {"id": "t2", "type": "general", "query": "q2", "tools": [], "depends_on": ["t1"]},
            ],
        })
        router = self._make_router(resp)

        state = {
            "messages": [HumanMessage(content="complex")],
            "intents": {"intents": ["data_query", "strategy"], "complexity": "composite", "summary": "complex"},
        }
        result = router(state)
        assert result["needs_plan"] is True
        assert len(result["sub_tasks"]) == 2
