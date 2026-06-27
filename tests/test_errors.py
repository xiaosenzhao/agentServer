from agent.core.errors import AgentTimeoutError, AgentExecutionError, WorkerError


class TestAgentTimeoutError:

    def test_message(self):
        e = AgentTimeoutError(300)
        assert "300s" in str(e)
        assert e.timeout_seconds == 300

    def test_with_node(self):
        e = AgentTimeoutError(60, node="router")
        assert "router" in str(e)
        assert e.node == "router"


class TestAgentExecutionError:

    def test_basic(self):
        e = AgentExecutionError("something failed", node="worker_data")
        assert "something failed" in str(e)
        assert e.node == "worker_data"

    def test_with_cause(self):
        cause = ValueError("bad value")
        e = AgentExecutionError("wrapped", cause=cause)
        assert e.cause is cause


class TestWorkerError:

    def test_message(self):
        e = WorkerError("data", "t1", "tool not found")
        assert "data" in str(e)
        assert "t1" in str(e)
        assert "tool not found" in str(e)
        assert e.worker_type == "data"
        assert e.task_id == "t1"
