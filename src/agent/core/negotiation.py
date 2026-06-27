from __future__ import annotations

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.core import content as C
from agent.core.prompts import PromptManager
from agent.core.state import AgentState
from agent.core.tracing import get_tracer, _now_ms

CONSULT_PATTERN = re.compile(r"\[CONSULT:(\w+)\]\s*(.*?)(?:\n|$)", re.DOTALL)

_FALLBACK_NEGOTIATION_PROMPT = """你是 {to_worker} 领域专家。另一位 {from_worker} 领域的同事完成了一项任务，希望你从 {to_worker} 的角度审阅并补充。

## 你需要做的

1. 审阅原始结果，指出任何不准确或遗漏的内容
2. 从你的专业领域补充有价值的信息或建议
3. 如果原始结果已经足够好，简要确认即可

输出格式：直接给出审阅意见和补充建议，简洁专业。不要重复原始结果。"""

WORKER_CONSULT_HINT = """

如果你的回答涉及其他领域（如数据结果需要策略解读，或策略建议需要数据验证），可以请求协商：
在回答末尾添加 [CONSULT:worker_type] 理由
例如：[CONSULT:strategy] 需要策略专家评估这个ROI数据的优化方向
可用 Worker 类型：{worker_types}
只在确实需要时使用，简单问题不要协商。"""


def parse_consultation_requests(
    task_id: str, worker_type: str, content: str,
) -> tuple[str, list[dict]]:
    """Parse [CONSULT:worker] markers from worker output.

    Returns (cleaned_content, list_of_requests).
    """
    requests = []
    for match in CONSULT_PATTERN.finditer(content):
        target_worker = match.group(1)
        reason = match.group(2).strip()
        requests.append({
            "from_task_id": task_id,
            "from_worker": worker_type,
            "to_worker": target_worker,
            "query": reason,
            "original_result": CONSULT_PATTERN.sub("", content).strip(),
        })

    cleaned = CONSULT_PATTERN.sub("", content).strip()
    return cleaned, requests


def create_negotiation_node(
    llm: BaseChatModel,
    worker_configs: dict,
    prompt_manager: PromptManager | None = None,
):
    negotiation_template = (
        prompt_manager.get("negotiation", _FALLBACK_NEGOTIATION_PROMPT)
        if prompt_manager else _FALLBACK_NEGOTIATION_PROMPT
    )
    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))
    valid_workers = set(worker_configs.keys())

    def negotiate_node(state: AgentState) -> dict:
        requests = state.get("consultation_requests", [])
        if not requests:
            return {}

        tracer = get_tracer()
        span = tracer.start_span("negotiation", "node") if tracer else None
        events: list[dict] = []

        results = list(state.get("results", []))
        results_by_task = {r["task_id"]: r for r in results}

        for req in requests:
            to_worker = req["to_worker"]
            if to_worker not in valid_workers:
                events.append(C.error(
                    f"协商目标 '{to_worker}' 不存在，跳过"
                ).to_dict())
                continue

            from_worker = req["from_worker"]
            prompt = negotiation_template.format(
                from_worker=from_worker,
                to_worker=to_worker,
            )

            review_msg = (
                f"请审阅以下 {from_worker} 的分析结果：\n\n"
                f"{req['original_result']}\n\n"
                f"协商原因：{req['query']}"
            )

            events.append(C.thinking(
                f"协商: {from_worker} → {to_worker}: {req['query'][:80]}"
            ).to_dict())

            t0 = _now_ms()
            response = llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(content=review_msg),
            ])
            if tracer and span:
                tracer.record_llm_call(model_name, _now_ms() - t0, span)

            review_content = response.content.strip()

            task_id = req["from_task_id"]
            if task_id in results_by_task:
                original = results_by_task[task_id]
                original["output"] = (
                    f"{original['output']}\n\n"
                    f"---\n"
                    f"【{to_worker} 审阅补充】\n{review_content}"
                )

            events.append(C.text(
                f"[协商完成] {to_worker} 已审阅 {from_worker} 的结果"
            ).to_dict())

        if tracer and span:
            tracer.end_span(span)

        return {
            "results": [],
            "consultation_requests": [],
            "stream_events": events,
        }

    return negotiate_node
