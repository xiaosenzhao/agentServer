from __future__ import annotations

from langchain_core.tools import tool

from agent.tools.result import ToolResult


@tool
def generate_copy(product: str, style: str = "专业") -> str:
    """为指定产品生成投放文案。style: 专业/活泼/促销。"""
    templates = {
        "专业": f"【{product}】精准导航，高效出行。立即体验智能路线规划，让每一程都更省时省心。",
        "活泼": f"🚗 {product}带你飞！告别堵车烦恼，一键智能避堵，出门就是好心情~",
        "促销": f"限时福利！使用{product}，新用户首单立减5元，老用户分享得积分！",
    }
    return ToolResult.ok(templates.get(style, templates["专业"])).serialize()


@tool
def review_content(content: str) -> str:
    """审核投放文案内容，检查合规性。"""
    issues = []
    if "免费" in content:
        issues.append("含'免费'字样，需确认是否符合广告法")
    if "最" in content:
        issues.append("含极限词'最'，建议修改")
    if not issues:
        return ToolResult.ok("文案审核通过，无合规问题。").serialize()
    return ToolResult.ok("文案审核发现问题：\n" + "\n".join(f"  - {i}" for i in issues)).serialize()


TOOLS = [generate_copy, review_content]
