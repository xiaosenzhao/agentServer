from __future__ import annotations

import random

from langchain_core.tools import tool

from agent.tools.result import ToolResult


@tool
def get_campaign_data(campaign: str, metric: str, period: str = "last_week") -> str:
    """查询指定投放计划的数据指标。metric 可选: ROI, CTR, CVR, DAU, cost, impressions。"""
    mock = {
        "ROI": round(random.uniform(0.8, 3.0), 2),
        "CTR": f"{round(random.uniform(1.0, 8.0), 2)}%",
        "CVR": f"{round(random.uniform(0.5, 5.0), 2)}%",
        "DAU": f"{random.randint(10, 500)}万",
        "cost": f"{random.randint(1, 50)}万元",
        "impressions": f"{random.randint(100, 5000)}万次",
    }
    value = mock.get(metric.upper(), f"{random.randint(1, 100)}")
    return ToolResult.ok(f"投放计划「{campaign}」{period}的{metric}: {value}").serialize()


@tool
def query_metrics(city: str, metric: str, period: str = "last_week") -> str:
    """按城市维度查询投放指标。"""
    mock_values = {"ROI": round(random.uniform(0.8, 3.0), 2), "CTR": f"{round(random.uniform(1.0, 8.0), 2)}%"}
    value = mock_values.get(metric.upper(), str(random.randint(1, 100)))
    return ToolResult.ok(f"{city} {period} {metric}: {value}").serialize()


TOOLS = [get_campaign_data, query_metrics]
