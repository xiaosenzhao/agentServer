from datetime import datetime

from langchain_core.tools import tool

from agent.tools.result import ToolResult


@tool
def send_notification(user_id: str, title: str, content: str) -> str:
    """向指定用户发送站内通知消息。"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return ToolResult.ok(f"通知已发送给 {user_id}：\n标题: {title}\n内容: {content}\n时间: {ts}").serialize()


@tool
def list_notifications(user_id: str, limit: int = 5) -> str:
    """查询用户的最近通知列表。"""
    mock = [
        {"title": "投放计划审核通过", "time": "2026-06-12 10:00", "read": True},
        {"title": "北京ROI低于预警线", "time": "2026-06-11 15:30", "read": False},
        {"title": "新版素材审核完成", "time": "2026-06-10 09:15", "read": True},
    ]
    lines = [f"用户 {user_id} 的最近通知："]
    for i, n in enumerate(mock[:limit], 1):
        status = "已读" if n["read"] else "未读"
        lines.append(f"  {i}. [{status}] {n['title']} ({n['time']})")
    return ToolResult.ok("\n".join(lines)).serialize()
