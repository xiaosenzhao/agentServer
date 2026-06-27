from agent.tools.scheduler.base import Scheduler, ScheduledTask


def create_scheduler(config) -> Scheduler:
    backend = config.scheduler.backend

    if backend == "redis":
        from agent.tools.scheduler.redis_scheduler import RedisScheduler
        return RedisScheduler(config.scheduler)

    if backend == "schedulerx":
        from agent.tools.scheduler.schedulerx_scheduler import SchedulerXScheduler
        return SchedulerXScheduler(config.scheduler)

    raise ValueError(f"Unknown scheduler backend: {backend}")


__all__ = ["Scheduler", "ScheduledTask", "create_scheduler"]
