from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.core.prompts import PromptManager
from agent.core.state import AgentState
from agent.core.tracing import get_tracer, _now_ms

_FALLBACK_AGGREGATE_PROMPT = """你是汇总助手。以下是多个专业 Agent 并行执行的结果，请将它们综合成一个连贯的最终回答。

要求：
- 整合所有结果，不要遗漏
- 保持逻辑通顺，适当组织结构
- 语气专业简洁
- 不要提及"多个Agent"或"子任务"等内部概念，用户不需要知道执行细节"""


def create_aggregator(llm: BaseChatModel, prompt_manager: PromptManager | None = None):
    aggregate_prompt = (
        prompt_manager.get("aggregator", _FALLBACK_AGGREGATE_PROMPT)
        if prompt_manager else _FALLBACK_AGGREGATE_PROMPT
    )
    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

    def aggregator_node(state: AgentState) -> dict:
        results = state.get("results", [])
        tracer = get_tracer()
        span = tracer.start_span("aggregator", "node") if tracer else None

        if not results:
            if tracer and span:
                tracer.end_span(span)
            return {"messages": [AIMessage(content="抱歉，没有获取到有效结果。")]}

        if len(results) == 1:
            if tracer and span:
                tracer.end_span(span)
            return {"messages": [AIMessage(content=results[0]["output"])]}

        results_text = "\n\n".join(
            f"【{r['type']}】任务: {r['query']}\n结果: {r['output']}"
            for r in results
        )

        t0 = _now_ms()
        response = llm.invoke([
            SystemMessage(content=aggregate_prompt),
            HumanMessage(content=f"以下是各专业Agent的执行结果：\n\n{results_text}\n\n请综合以上结果，给出最终回答。"),
        ])
        if tracer and span:
            tracer.record_llm_call(model_name, _now_ms() - t0, span)
            tracer.end_span(span)

        return {"messages": [AIMessage(content=response.content)]}

    return aggregator_node
