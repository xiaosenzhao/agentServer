from __future__ import annotations

import random

from langchain_core.tools import tool

from agent.tools.result import ToolResult


@tool
def analyze_roi(campaign: str) -> str:
    """分析投放计划的ROI表现，给出优化建议。"""
    roi = round(random.uniform(0.8, 3.0), 2)
    if roi < 1.5:
        suggestion = "建议收缩低效渠道，聚焦高转化人群包"
    else:
        suggestion = "ROI表现健康，可适当扩量测试新渠道"
    return ToolResult.ok(f"「{campaign}」当前ROI={roi}。{suggestion}").serialize()


@tool
def suggest_audience(target: str, city: str = "") -> str:
    """根据目标描述推荐人群圈选策略。"""
    audiences = [
        f"高频出行用户（月活>15次）",
        f"近30天搜索过「{target}」的用户",
        f"竞品流失用户（近7天卸载竞品APP）",
    ]
    city_str = f"（{city}地区）" if city else ""
    lines = [f"推荐人群圈选策略{city_str}："]
    for i, a in enumerate(audiences, 1):
        size = random.randint(10, 200)
        lines.append(f"  {i}. {a} — 预估覆盖 {size}万人")
    return ToolResult.ok("\n".join(lines)).serialize()


TOOLS = [analyze_roi, suggest_audience]
