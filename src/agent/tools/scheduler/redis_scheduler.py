"""Redis-based distributed scheduler.

Uses Sorted Set for scheduling, SET NX for distributed locking,
and SETEX for heartbeat. No local task list — Redis is the single source of truth.

Requires: redis>=5.0, croniter
Server: Redis 8.0+ or Redis Stack 7.2+
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime

from agent.tools.scheduler.base import Scheduler, ScheduledTask
from agent.tools.scheduler.cron_utils import calc_next_run_ms


class RedisScheduler(Scheduler):

    def __init__(self, config):
        import redis as redis_lib
        self.r = redis_lib.from_url(config.redis_url, decode_responses=True)
        self.prefix = config.prefix
        self.instance_id = f"inst_{uuid.uuid4().hex[:8]}"
        self.heartbeat_interval = config.heartbeat_interval
        self.heartbeat_ttl = config.heartbeat_ttl
        self.lock_ttl = config.lock_ttl
        self.poll_interval = config.poll_interval
        self._running = False
        self._thread: threading.Thread | None = None

    # ── Keys ──

    def _schedule_key(self) -> str:
        return f"{self.prefix}:cron:schedule"

    def _detail_key(self, task_id: str) -> str:
        return f"{self.prefix}:cron:detail:{task_id}"

    def _lock_key(self, task_id: str) -> str:
        return f"{self.prefix}:cron:lock:{task_id}"

    def _heartbeat_key(self) -> str:
        return f"{self.prefix}:heartbeat:{self.instance_id}"

    def _user_tasks_key(self, user_id: str) -> str:
        return f"{self.prefix}:cron:user:{user_id}"

    # ── CRUD ──

    def create_task(self, task: ScheduledTask) -> str:
        if not task.task_id:
            task.task_id = f"task_{uuid.uuid4().hex[:8]}"
        if not task.created_at:
            task.created_at = datetime.now().isoformat()

        now_ms = time.time() * 1000
        task.next_run = calc_next_run_ms(task.cron, now_ms)

        detail = {
            "task_id": task.task_id,
            "user_id": task.user_id,
            "name": task.name,
            "cron": task.cron,
            "action": task.action,
            "params": json.dumps(task.params, ensure_ascii=False),
            "created_at": task.created_at,
            "status": "active",
            "retry_on_failure": "1" if task.retry_on_failure else "0",
            "timeout_seconds": str(task.timeout_seconds),
            "kill_on_timeout": "1" if task.kill_on_timeout else "0",
        }
        self.r.hset(self._detail_key(task.task_id), mapping=detail)
        self.r.zadd(self._schedule_key(), {task.task_id: task.next_run})
        self.r.sadd(self._user_tasks_key(task.user_id), task.task_id)

        return task.task_id

    def delete_task(self, task_id: str, user_id: str) -> bool:
        detail_key = self._detail_key(task_id)
        if not self.r.exists(detail_key):
            return False
        self.r.delete(detail_key)
        self.r.zrem(self._schedule_key(), task_id)
        self.r.srem(self._user_tasks_key(user_id), task_id)
        self.r.delete(self._lock_key(task_id))
        return True

    def list_tasks(self, user_id: str) -> list[ScheduledTask]:
        task_ids = self.r.smembers(self._user_tasks_key(user_id))
        tasks = []
        for tid in sorted(task_ids):
            task = self.get_task(tid)
            if task:
                tasks.append(task)
        return tasks

    def get_task(self, task_id: str) -> ScheduledTask | None:
        data = self.r.hgetall(self._detail_key(task_id))
        if not data:
            return None
        score = self.r.zscore(self._schedule_key(), task_id)
        return ScheduledTask(
            task_id=data["task_id"],
            user_id=data.get("user_id", ""),
            name=data.get("name", ""),
            cron=data.get("cron", ""),
            action=data.get("action", ""),
            params=json.loads(data.get("params", "{}")),
            created_at=data.get("created_at", ""),
            next_run=score or 0,
            status=data.get("status", "active"),
            retry_on_failure=data.get("retry_on_failure", "1") == "1",
            timeout_seconds=int(data.get("timeout_seconds", "120")),
            kill_on_timeout=data.get("kill_on_timeout", "1") == "1",
        )

    # ── Scheduler Loop ──

    def start(self, execute_callback) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, args=(execute_callback,), daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self, execute_callback):
        while self._running:
            try:
                self._heartbeat()
                self._poll_and_execute(execute_callback)
            except Exception as e:
                print(f"  [Scheduler] error: {e}")
            time.sleep(self.poll_interval)

    def _heartbeat(self):
        self.r.setex(
            self._heartbeat_key(),
            self.heartbeat_ttl,
            json.dumps({
                "instance_id": self.instance_id,
                "last_beat": datetime.now().isoformat(),
            }),
        )

    def _poll_and_execute(self, execute_callback):
        now_ms = time.time() * 1000
        due = self.r.zrangebyscore(self._schedule_key(), 0, now_ms, start=0, num=20)

        for task_id in due:
            got_lock = self.r.set(
                self._lock_key(task_id), self.instance_id,
                nx=True, ex=self.lock_ttl,
            )
            if not got_lock:
                continue

            task = self.get_task(task_id)
            if not task:
                self.r.delete(self._lock_key(task_id))
                continue

            overdue_ms = now_ms - task.next_run
            is_missed = overdue_ms > self.lock_ttl * 1000

            if is_missed and not task.retry_on_failure:
                print(f"  [Scheduler] task {task_id} missed (overdue {overdue_ms/1000:.0f}s), "
                      f"retry_on_failure=false, skipping to next cycle")
                next_run = calc_next_run_ms(task.cron, now_ms)
                self.r.zadd(self._schedule_key(), {task_id: next_run})
                self.r.delete(self._lock_key(task_id))
                continue

            if is_missed:
                print(f"  [Scheduler] task {task_id} missed (overdue {overdue_ms/1000:.0f}s), "
                      f"retry_on_failure=true, re-executing")

            self._execute_with_timeout(task, execute_callback, now_ms)

    def _execute_with_timeout(self, task, execute_callback, now_ms):
        lock_key = self._lock_key(task.task_id)
        timeout = task.timeout_seconds
        kill = task.kill_on_timeout

        watchdog_running = True

        def watchdog():
            renew_interval = max(timeout // 3, 5)
            while watchdog_running:
                time.sleep(renew_interval)
                if not watchdog_running:
                    break
                self.r.expire(lock_key, timeout + 30)

        if not kill:
            wd_thread = threading.Thread(target=watchdog, daemon=True)
            wd_thread.start()

        try:
            if kill:
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(execute_callback, task)
                    try:
                        future.result(timeout=timeout)
                    except concurrent.futures.TimeoutError:
                        print(f"  [Scheduler] task {task.task_id} timed out after {timeout}s, "
                              f"kill_on_timeout=true, terminated")
            else:
                execute_callback(task)
        except Exception as e:
            print(f"  [Scheduler] task {task.task_id} failed: {e}")
        finally:
            watchdog_running = False
            next_run = calc_next_run_ms(task.cron, now_ms)
            self.r.zadd(self._schedule_key(), {task.task_id: next_run})
            self.r.delete(lock_key)
