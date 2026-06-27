from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.core import content as C
from agent.core.prompts import PromptManager
from agent.core.state import AgentState
from agent.core.tracing import get_tracer, _now_ms

_FALLBACK_PLANNER_PROMPT = """你是一个执行计划生成器。根据以下子任务列表，生成一份清晰的执行计划供用户确认。

## 子任务列表

{tasks_json}

## 要求

1. 用 Markdown 格式输出计划，包含编号步骤
2. 每个步骤说明：做什么、使用哪些工具、预期产出
3. 标注步骤间的依赖关系（如有）
4. 不要在末尾添加确认提示语（系统会自动添加确认按钮）
5. 语言简洁专业"""

CONFIRM_KEYWORDS = {"执行", "确认", "开始", "go", "ok", "确定", "好的", "可以", "没问题", "proceed", "yes"}


def is_plan_confirm(text: str) -> bool:
    text = text.strip().lower()
    return any(kw in text for kw in CONFIRM_KEYWORDS)


def create_planner(llm: BaseChatModel, prompt_manager: PromptManager | None = None):
    raw_template = (
        prompt_manager.get("planner", _FALLBACK_PLANNER_PROMPT)
        if prompt_manager else _FALLBACK_PLANNER_PROMPT
    )
    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

    def planner_node(state: AgentState) -> dict:
        import json
        sub_tasks = state.get("sub_tasks", [])
        tracer = get_tracer()
        span = tracer.start_span("planner", "node") if tracer else None

        tasks_json = json.dumps(sub_tasks, ensure_ascii=False, indent=2)
        prompt = raw_template.format(tasks_json=tasks_json)
        t0 = _now_ms()
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="请生成执行计划。"),
        ])
        if tracer and span:
            tracer.record_llm_call(model_name, _now_ms() - t0, span)
            tracer.end_span(span)

        plan_text = response.content

        confirm_part = C.confirm("以上执行计划是否确认？", confirm_label="执行", reject_label="取消")
        reply_msg = AIMessage(
            content=plan_text,
            additional_kwargs={"content_parts": [C.text(plan_text), confirm_part]},
        )

        return {
            "plan": plan_text,
            "plan_tasks": sub_tasks,
            "messages": [reply_msg],
            "sub_tasks": [],
            "results": [],
            "stream_events": [C.text("[Plan] 已生成执行计划，等待确认").to_dict()],
        }

    return planner_node
