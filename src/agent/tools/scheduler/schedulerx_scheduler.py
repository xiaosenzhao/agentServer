"""Alibaba Cloud SchedulerX backend.

Creates HTTP-callback jobs via SchedulerX OpenAPI. Task configs are mapped
to SchedulerX native parameters so behavior is equivalent to the Redis backend.

Feature mapping:
  retry_on_failure  → SchedulerX max_attempt (True=3, False=0)
  timeout_seconds   → SchedulerX execute_timeout
  kill_on_timeout   → SchedulerX timeout_kill_enable

Requires: alibabacloud-schedulerx2 SDK
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime

from agent.tools.scheduler.base import Scheduler, ScheduledTask


class SchedulerXScheduler(Scheduler):

    def __init__(self, config):
        from alibabacloud_schedulerx2_20190430.client import Client
        from alibabacloud_tea_openapi.models import Config

        api_config = Config(
            access_key_id=config.access_key_id,
            access_key_secret=config.access_key_secret,
            endpoint=config.endpoint,
        )
        self.client = Client(api_config)
        self.namespace = config.namespace
        self.group_id = config.group_id
        self.callback_url = config.callback_url
        self._task_map: dict[str, int] = {}

    def create_task(self, task: ScheduledTask) -> str:
        from alibabacloud_schedulerx2_20190430.models import CreateJobRequest

        if not task.task_id:
            task.task_id = f"task_{uuid.uuid4().hex[:8]}"
        if not task.created_at:
            task.created_at = datetime.now().isoformat()

        callback_body = json.dumps({
            "user_id": task.user_id,
            "message": task.params.get("message", task.name),
            "session_id": task.params.get("session_id", f"cron_{task.task_id}"),
            "task_id": task.task_id,
        }, ensure_ascii=False)

        # retry_on_failure → max_attempt
        max_attempt = 3 if task.retry_on_failure else 0

        request = CreateJobRequest(
            namespace=self.namespace,
            group_id=self.group_id,
            name=f"{task.user_id}_{task.name}",
            description=json.dumps({
                "agent_task_id": task.task_id,
                "user_id": task.user_id,
                "retry_on_failure": task.retry_on_failure,
                "timeout_seconds": task.timeout_seconds,
                "kill_on_timeout": task.kill_on_timeout,
            }),
            job_type="http",
            content=json.dumps({
                "url": self.callback_url,
                "method": "POST",
                "body": callback_body,
                "contentType": "application/json",
            }),
            time_config=json.dumps({
                "timeType": 1,
                "timeExpression": task.cron,
            }),
            max_attempt=max_attempt,
            attempt_interval=30,
            execute_timeout=task.timeout_seconds,
            timeout_kill_enable=task.kill_on_timeout,
        )

        response = self.client.create_job(request)
        job_id = response.body.data.job_id
        self._task_map[task.task_id] = job_id

        return task.task_id

    def delete_task(self, task_id: str, user_id: str) -> bool:
        from alibabacloud_schedulerx2_20190430.models import DeleteJobRequest

        job_id = self._task_map.get(task_id)
        if not job_id:
            return False

        request = DeleteJobRequest(
            namespace=self.namespace,
            group_id=self.group_id,
            job_id=job_id,
        )
        try:
            self.client.delete_job(request)
            del self._task_map[task_id]
            return True
        except Exception:
            return False

    def list_tasks(self, user_id: str) -> list[ScheduledTask]:
        from alibabacloud_schedulerx2_20190430.models import ListJobsRequest

        request = ListJobsRequest(
            namespace=self.namespace,
            group_id=self.group_id,
            job_name=f"{user_id}_",
        )
        try:
            response = self.client.list_jobs(request)
            tasks = []
            for job in response.body.data.jobs or []:
                meta = {}
                try:
                    meta = json.loads(job.description) if job.description else {}
                except (json.JSONDecodeError, TypeError):
                    pass

                tasks.append(ScheduledTask(
                    task_id=meta.get("agent_task_id", str(job.job_id)),
                    user_id=meta.get("user_id", user_id),
                    name=job.name.removeprefix(f"{user_id}_") if job.name else "",
                    cron=job.time_config.time_expression if job.time_config else "",
                    action="chat",
                    status="active" if job.status == 1 else "paused",
                    retry_on_failure=meta.get("retry_on_failure", True),
                    timeout_seconds=meta.get("timeout_seconds", 120),
                    kill_on_timeout=meta.get("kill_on_timeout", True),
                ))
                self._task_map[meta.get("agent_task_id", str(job.job_id))] = job.job_id
            return tasks
        except Exception:
            return []

    def get_task(self, task_id: str) -> ScheduledTask | None:
        from alibabacloud_schedulerx2_20190430.models import GetJobInfoRequest

        job_id = self._task_map.get(task_id)
        if not job_id:
            return None

        request = GetJobInfoRequest(
            namespace=self.namespace,
            group_id=self.group_id,
            job_id=job_id,
        )
        try:
            response = self.client.get_job_info(request)
            job = response.body.data
            meta = {}
            try:
                meta = json.loads(job.description) if job.description else {}
            except (json.JSONDecodeError, TypeError):
                pass

            return ScheduledTask(
                task_id=task_id,
                user_id=meta.get("user_id", ""),
                name=job.name or "",
                cron=job.time_config.time_expression if job.time_config else "",
                action="chat",
                status="active" if job.status == 1 else "paused",
                retry_on_failure=meta.get("retry_on_failure", True),
                timeout_seconds=meta.get("timeout_seconds", 120),
                kill_on_timeout=meta.get("kill_on_timeout", True),
            )
        except Exception:
            return None

    def start(self, execute_callback) -> None:
        # SchedulerX handles scheduling externally via HTTP callback
        pass

    def stop(self) -> None:
        pass
