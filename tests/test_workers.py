from agent.config import WorkerConfig
from agent.core.workers import create_worker
from agent.hooks.manager import HookManager
from agent.tools.registry import ToolRegistry
from tests.conftest import MockLLM, mock_tool_a, mock_tool_b


class TestWorker:

    def _make_worker(self, llm, tools=None, **kwargs):
        reg = ToolRegistry()
        if tools:
            for t in tools:
                reg.register(t)
        cfg = WorkerConfig(system_prompt="test worker", tools=[t.name for t in (tools or [])])
        hm = HookManager()
        return create_worker("test", cfg, llm, reg, hm, **kwargs)

    def test_simple_response(self):
        llm = MockLLM(responses=["the answer is 42"])
        worker = self._make_worker(llm)

        state = {
            "current_task": {"id": "t1", "type": "test", "query": "what is 42?", "tools": []},
        }
        result = worker(state)

        assert len(result["results"]) == 1
        assert result["results"][0]["output"] == "the answer is 42"
        assert result["completed_task_ids"] == ["t1"]

    def test_worker_with_system_prompt_override(self):
        llm = MockLLM(responses=["custom response"])
        worker = self._make_worker(llm)

        state = {
            "current_task": {
                "id": "t1", "type": "test", "query": "test",
                "tools": [], "system_prompt": "You are a custom expert.",
            },
        }
        result = worker(state)
        assert result["results"][0]["output"] == "custom response"

    def test_worker_returns_stream_events(self):
        llm = MockLLM(responses=["result"])
        worker = self._make_worker(llm)

        state = {
            "current_task": {"id": "t1", "type": "test", "query": "q", "tools": []},
        }
        result = worker(state)
        assert "stream_events" in result

    def test_worker_timeout(self):
        class SlowLLM(MockLLM):
            def invoke(self, messages, **kwargs):
                import time
                time.sleep(0.1)
                return super().invoke(messages, **kwargs)

        llm = SlowLLM(responses=["done"])
        worker = self._make_worker(llm, timeout_seconds=0)
        state = {
            "current_task": {"id": "t1", "type": "test", "query": "q", "tools": []},
        }
        result = worker(state)
        assert result["results"][0]["output"] == "done"


class TestWorkerConsultation:

    def test_consultation_marker_parsed(self):
        response = "ROI is 2.3\n[CONSULT:strategy] need strategy review"
        llm = MockLLM(responses=[response])
        reg = ToolRegistry()
        cfg = WorkerConfig(system_prompt="data expert")
        hm = HookManager()
        worker = create_worker(
            "data", cfg, llm, reg, hm,
            enable_consultation=True,
            available_worker_types=["data", "strategy"],
        )

        state = {
            "current_task": {"id": "t1", "type": "data", "query": "ROI query", "tools": []},
        }
        result = worker(state)

        assert "consultation_requests" in result
        assert len(result["consultation_requests"]) == 1
        assert result["consultation_requests"][0]["to_worker"] == "strategy"
        assert "ROI is 2.3" in result["results"][0]["output"]
        assert "[CONSULT:" not in result["results"][0]["output"]

    def test_no_consultation_when_disabled(self):
        response = "result [CONSULT:strategy] test"
        llm = MockLLM(responses=[response])
        reg = ToolRegistry()
        cfg = WorkerConfig(system_prompt="worker")
        hm = HookManager()
        worker = create_worker("data", cfg, llm, reg, hm, enable_consultation=False)

        state = {
            "current_task": {"id": "t1", "type": "data", "query": "q", "tools": []},
        }
        result = worker(state)
        assert "consultation_requests" not in result
