from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ScheduledTask:
    task_id: str
    user_id: str
    name: str
    cron: str
    action: str
    params: dict = field(default_factory=dict)
    created_at: str = ""
    next_run: float = 0
    status: str = "active"
    retry_on_failure: bool = True
    timeout_seconds: int = 120
    kill_on_timeout: bool = True

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "user_id": self.user_id,
            "name": self.name,
            "cron": self.cron,
            "action": self.action,
            "params": self.params,
            "created_at": self.created_at,
            "next_run": datetime.fromtimestamp(self.next_run / 1000).strftime("%Y-%m-%d %H:%M:%S") if self.next_run else "",
            "status": self.status,
            "retry_on_failure": self.retry_on_failure,
            "timeout_seconds": self.timeout_seconds,
            "kill_on_timeout": self.kill_on_timeout,
        }


class Scheduler(ABC):

    @abstractmethod
    def create_task(self, task: ScheduledTask) -> str:
        """Create a scheduled task. Returns task_id."""
        ...

    @abstractmethod
    def delete_task(self, task_id: str, user_id: str) -> bool:
        ...

    @abstractmethod
    def list_tasks(self, user_id: str) -> list[ScheduledTask]:
        ...

    @abstractmethod
    def get_task(self, task_id: str) -> ScheduledTask | None:
        ...

    @abstractmethod
    def start(self, execute_callback) -> None:
        """Start the scheduler loop. execute_callback(task) is called for due tasks."""
        ...

    @abstractmethod
    def stop(self) -> None:
        ...
