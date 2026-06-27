from __future__ import annotations

from langchain_core.tools import tool

from agent.tools.result import ToolResult

_scheduler = None


def init_scheduler_tools(config):
    global _scheduler
    if not config.scheduler.enabled:
        return
    from agent.tools.scheduler import create_scheduler
    _scheduler = create_scheduler(config)


def get_scheduler():
    return _scheduler


@tool
def create_scheduled_task(
    name: str, cron: str, message: str, user_id: str,
    retry_on_failure: bool = True,
    timeout_seconds: int = 120,
    kill_on_timeout: bool = True,
) -> str:
    """创建定时任务。调用此工具前，你必须先向用户确认以下配置项，告知默认值，让用户选择或直接采用默认：

    必填项：
    - name: 任务名称
    - cron: 调度规则，'分 时 日 月 周' 格式，如 '0 9 * * *' 表示每天9点
    - message: 到期时执行的指令内容

    可选项（告知用户默认值，用户可选择默认）：
    - retry_on_failure: 服务宕机后是否补执行（默认: True 补执行）。报表类任务建议True，通知类任务建议False
    - timeout_seconds: 超时时间秒数（默认: 120秒）
    - kill_on_timeout: 超时后是否终止任务（默认: True 终止）。长耗时任务建议False

    向用户确认的话术示例：
    「请确认以下配置：
    1. 故障恢复策略：宕机后补执行（默认） / 跳过等下次
    2. 超时时间：120秒（默认）
    3. 超时处理：终止任务（默认） / 继续执行
    可以直接采用默认配置，或告诉我需要调整哪项。」"""
    if _scheduler is None:
        return ToolResult.fail("定时任务未启用").serialize()
    from agent.tools.scheduler.base import ScheduledTask
    task = ScheduledTask(
        task_id="", user_id=user_id, name=name, cron=cron,
        action="chat", params={"message": message},
        retry_on_failure=retry_on_failure,
        timeout_seconds=timeout_seconds,
        kill_on_timeout=kill_on_timeout,
    )
    tid = _scheduler.create_task(task)
    retry_str = "宕机补执行" if retry_on_failure else "宕机跳过"
    timeout_str = f"超时{timeout_seconds}s{'终止' if kill_on_timeout else '继续执行'}"
    return ToolResult.ok(f"定时任务已创建: {name} (ID: {tid})，调度: {cron}，故障策略: {retry_str}，{timeout_str}").serialize()


@tool
def list_scheduled_tasks(user_id: str) -> str:
    """列出用户的所有定时任务。"""
    if _scheduler is None:
        return ToolResult.fail("定时任务未启用").serialize()
    tasks = _scheduler.list_tasks(user_id)
    if not tasks:
        return ToolResult.ok("暂无定时任务。").serialize()
    lines = [f"共 {len(tasks)} 个定时任务："]
    for t in tasks:
        lines.append(f"  {t.task_id}: {t.name} | cron={t.cron} | next={t.to_dict()['next_run']}")
    return ToolResult.ok("\n".join(lines)).serialize()


@tool
def delete_scheduled_task(task_id: str, user_id: str) -> str:
    """删除定时任务。"""
    if _scheduler is None:
        return ToolResult.fail("定时任务未启用").serialize()
    ok = _scheduler.delete_task(task_id, user_id)
    if ok:
        return ToolResult.ok(f"定时任务 {task_id} 已删除。").serialize()
    return ToolResult.fail(f"未找到任务 {task_id}").serialize()


TOOLS = [create_scheduled_task, list_scheduled_tasks, delete_scheduled_task]
