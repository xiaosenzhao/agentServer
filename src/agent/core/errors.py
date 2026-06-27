from __future__ import annotations


class AgentTimeoutError(Exception):
    """Raised when graph execution exceeds the configured timeout."""

    def __init__(self, timeout_seconds: int, node: str = ""):
        self.timeout_seconds = timeout_seconds
        self.node = node
        detail = f" (node={node})" if node else ""
        super().__init__(f"Agent execution timed out after {timeout_seconds}s{detail}")


class AgentExecutionError(Exception):
    """Raised when an unrecoverable error occurs during graph execution."""

    def __init__(self, message: str, node: str = "", cause: Exception | None = None):
        self.node = node
        self.cause = cause
        super().__init__(message)


class WorkerError(Exception):
    """Raised when a worker node fails unrecoverably."""

    def __init__(self, worker_type: str, task_id: str, message: str):
        self.worker_type = worker_type
        self.task_id = task_id
        super().__init__(f"Worker '{worker_type}' failed on task '{task_id}': {message}")
