from agent.config import WorkerConfig
from agent.core.negotiation import (
    create_negotiation_node,
    parse_consultation_requests,
)
from tests.conftest import MockLLM


class TestParseConsultationRequests:

    def test_single_marker(self):
        content = "ROI is 2.3\n[CONSULT:strategy] need optimization advice"
        cleaned, reqs = parse_consultation_requests("t1", "data", content)
        assert len(reqs) == 1
        assert reqs[0]["to_worker"] == "strategy"
        assert reqs[0]["from_worker"] == "data"
        assert reqs[0]["from_task_id"] == "t1"
        assert "need optimization advice" in reqs[0]["query"]
        assert "[CONSULT:" not in cleaned
        assert "ROI is 2.3" in cleaned

    def test_no_marker(self):
        content = "Simple result without consultation"
        cleaned, reqs = parse_consultation_requests("t1", "data", content)
        assert reqs == []
        assert cleaned == content

    def test_multiple_markers(self):
        content = "Result\n[CONSULT:strategy] reason1\n[CONSULT:content] reason2"
        cleaned, reqs = parse_consultation_requests("t1", "data", content)
        assert len(reqs) == 2
        assert {r["to_worker"] for r in reqs} == {"strategy", "content"}


class TestNegotiationNode:

    def test_no_requests(self):
        llm = MockLLM()
        node = create_negotiation_node(llm, {"data": WorkerConfig(), "strategy": WorkerConfig()})
        state = {"consultation_requests": [], "results": []}
        result = node(state)
        assert result == {}

    def test_valid_consultation(self):
        llm = MockLLM(responses=["strategy review: looks good, suggest A/B test"])
        workers = {
            "data": WorkerConfig(system_prompt="data expert"),
            "strategy": WorkerConfig(system_prompt="strategy expert"),
        }
        node = create_negotiation_node(llm, workers)

        state = {
            "consultation_requests": [{
                "from_task_id": "t1",
                "from_worker": "data",
                "to_worker": "strategy",
                "query": "need strategy review",
                "original_result": "ROI is 2.3",
            }],
            "results": [{
                "task_id": "t1",
                "type": "data",
                "query": "check ROI",
                "tools_used": [],
                "output": "ROI is 2.3",
            }],
        }
        result = node(state)
        assert "stream_events" in result

    def test_invalid_worker_skipped(self):
        llm = MockLLM()
        workers = {"data": WorkerConfig()}
        node = create_negotiation_node(llm, workers)

        state = {
            "consultation_requests": [{
                "from_task_id": "t1",
                "from_worker": "data",
                "to_worker": "nonexistent",
                "query": "test",
                "original_result": "data",
            }],
            "results": [],
        }
        result = node(state)
        error_events = [e for e in result.get("stream_events", []) if e.get("type") == "error"]
        assert len(error_events) == 1
