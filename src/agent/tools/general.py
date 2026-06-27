from __future__ import annotations

import random
from datetime import datetime

from langchain_core.tools import tool

from agent.tools.result import ToolResult


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气信息。"""
    weathers = ["晴", "多云", "阴", "小雨", "大雨", "雷阵雨", "小雪"]
    weather = random.choice(weathers)
    temp = random.randint(15, 35)
    humidity = random.randint(30, 90)
    return ToolResult.ok(f"{city}当前天气：{weather}，温度 {temp}°C，湿度 {humidity}%").serialize()


@tool
def search_poi(keyword: str, city: str) -> str:
    """根据关键词搜索指定城市的周边地点/兴趣点(POI)。"""
    mock_results = {
        "餐厅": [
            {"name": "老北京炸酱面", "address": f"{city}朝阳区建国路88号", "distance": "500m"},
            {"name": "海底捞火锅", "address": f"{city}海淀区中关村大街1号", "distance": "1.2km"},
        ],
    }
    results = mock_results.get(keyword, [
        {"name": f"{keyword}示例店铺A", "address": f"{city}市中心商业街12号", "distance": "600m"},
    ])
    lines = [f"在{city}搜索「{keyword}」，找到 {len(results)} 个结果："]
    for i, r in enumerate(results, 1):
        lines.append(f"  {i}. {r['name']} - {r['address']}（{r['distance']}）")
    return ToolResult.ok("\n".join(lines)).serialize()


@tool
def get_current_time() -> str:
    """获取当前的日期和时间。"""
    return ToolResult.ok(datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")).serialize()


TOOLS = [get_weather, search_poi, get_current_time]
