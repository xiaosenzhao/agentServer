from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.core.multimodal import extract_text
from agent.core.prompts import PromptManager
from agent.core.state import AgentState
from agent.core.tracing import get_tracer, _now_ms

_FALLBACK_PROMPT = """你是意图分类器。根据用户输入，识别其意图类别和复杂度。

## 意图类别（可多选）

- **data_query**: 查询数据、指标、报表（如 ROI、CTR、DAU、投放效果、转化率）
- **strategy**: 投放策略分析、优化建议、人群圈选、竞品分析
- **content**: 文案生成、内容审核、素材创作
- **notification**: 发送通知、查看消息、设置提醒
- **scheduled_task**: 创建/管理定时任务
- **knowledge**: 查阅文档、搜索知识库
- **general**: 闲聊、问时间天气、搜索地点等通用问题

## 复杂度

- **simple**: 单一意图，一步完成
- **composite**: 多意图组合或需要多步骤完成

## 输出格式

输出 JSON（不要输出其他内容）：
```json
{"intents": ["data_query"], "complexity": "simple", "summary": "一句话概括用户意图"}
```"""

INTENT_TO_WORKER = {
    "data_query": "data",
    "strategy": "strategy",
    "content": "content",
    "notification": "general",
    "scheduled_task": "general",
    "knowledge": "general",
    "general": "general",
}


def create_intent_classifier(llm: BaseChatModel, prompt_manager: PromptManager | None = None):
    intent_prompt = (
        prompt_manager.get("intent_classifier", _FALLBACK_PROMPT)
        if prompt_manager else _FALLBACK_PROMPT
    )
    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

    def intent_node(state: AgentState) -> dict:
        tracer = get_tracer()
        span = tracer.start_span("intent_classifier", "node") if tracer else None

        messages = state["messages"]
        last_msg = messages[-1]
        user_text = extract_text(last_msg)

        t0 = _now_ms()
        response = llm.invoke([
            SystemMessage(content=intent_prompt),
            HumanMessage(content=user_text),
        ])
        if tracer and span:
            tracer.record_llm_call(model_name, _now_ms() - t0, span)
            tracer.end_span(span)

        try:
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(content)
        except (json.JSONDecodeError, IndexError):
            result = {"intents": ["general"], "complexity": "simple", "summary": user_text[:50]}

        return {"intents": result}

    return intent_node
