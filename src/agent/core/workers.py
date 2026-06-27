from __future__ import annotations

import traceback

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.config import WorkerConfig
from agent.core import content as C
from agent.core.prompts import PromptManager
from agent.core.tracing import get_tracer, _now_ms
from agent.hooks import HookResult
from agent.hooks.manager import HookManager
from agent.tools.registry import ToolRegistry
from agent.tools.result import ToolResult

_FALLBACK_ERROR_RECOVERY = """工具调用失败。请分析失败原因并决定下一步：
1. 如果是参数错误 → 修改参数重试
2. 如果该工具不适用 → 换一个工具
3. 如果无法恢复 → 直接回答用户，说明无法完成及原因

失败信息：{error}
工具：{tool}
参数：{args}"""

MAX_CONSECUTIVE_FAILURES = 2


def create_worker(
    worker_type: str,
    worker_config: WorkerConfig,
    llm: BaseChatModel,
    tool_registry: ToolRegistry,
    hook_manager: HookManager,
    prompt_manager: PromptManager | None = None,
    timeout_seconds: int = 0,
    enable_consultation: bool = False,
    available_worker_types: list[str] | None = None,
):
    prompt = worker_config.system_prompt or f"你是 {worker_type} 领域专家。"
    if enable_consultation and available_worker_types:
        from agent.core.negotiation import WORKER_CONSULT_HINT
        other_workers = [w for w in available_worker_types if w != worker_type]
        if other_workers:
            prompt += WORKER_CONSULT_HINT.format(worker_types=", ".join(other_workers))
    error_recovery_template = (
        prompt_manager.get("error_recovery", _FALLBACK_ERROR_RECOVERY)
        if prompt_manager else _FALLBACK_ERROR_RECOVERY
    )
    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

    def worker_node(state: dict) -> dict:
        task = state["current_task"]
        task_tool_names = task.get("tools", [])
        tracer = get_tracer()
        span = tracer.start_span(f"worker_{worker_type}", "node", task_id=task["id"]) if tracer else None
        events: list[dict] = []

        worker_prompt = task.get("system_prompt", prompt)

        tools = tool_registry.get_by_names(task_tool_names) if task_tool_names else []

        if tools:
            worker_llm = llm.bind_tools(tools)
        else:
            worker_llm = llm

        task_images = task.get("images", [])
        if task_images:
            query_content: list[dict] = [{"type": "text", "text": task["query"]}]
            query_content.extend(task_images)
            query_msg = HumanMessage(content=query_content)
        else:
            query_msg = HumanMessage(content=task["query"])

        messages = [
            SystemMessage(content=worker_prompt),
            query_msg,
        ]

        consecutive_failures = 0
        start_time = _now_ms()

        for _ in range(5):
            if timeout_seconds > 0 and (_now_ms() - start_time) / 1000 > timeout_seconds:
                events.append(C.error(f"Worker 超时 ({timeout_seconds}s)").to_dict() | {"worker": worker_type})
                break

            t0 = _now_ms()
            response = worker_llm.invoke(messages)
            if tracer and span:
                tracer.record_llm_call(model_name, _now_ms() - t0, span)

            messages.append(response)

            if response.content and hasattr(response, "tool_calls") and response.tool_calls:
                events.append(C.thinking(response.content).to_dict() | {"worker": worker_type})

            if not (hasattr(response, "tool_calls") and response.tool_calls):
                break

            for tc in response.tool_calls:
                tool_fn = next((t for t in tools if t.name == tc["name"]), None)
                if not tool_fn:
                    err_msg = f"工具 {tc['name']} 不存在。可用工具: {[t.name for t in tools]}"
                    messages.append(ToolMessage(content=f"错误：{err_msg}", tool_call_id=tc["id"]))
                    events.append(C.tool_use(tc["name"], tc["args"], result=err_msg, success=False).to_dict() | {"worker": worker_type})
                    consecutive_failures += 1
                    continue

                events.append(C.tool_use(tc["name"], tc["args"]).to_dict() | {"worker": worker_type})

                ctx = {"tool": tc["name"], "args": tc["args"], "context": f"Worker: {worker_type}, Task: {task['query']}"}
                result_code, ctx = hook_manager.trigger("before_tool_call", **ctx)
                if result_code == HookResult.ABORT:
                    abort_reason = ctx.get("abort_reason", "操作被拦截。")
                    messages.append(ToolMessage(content=abort_reason, tool_call_id=tc["id"]))
                    events.append(C.tool_use(tc["name"], tc["args"], result=abort_reason, success=False).to_dict() | {"worker": worker_type})
                    continue

                t0 = _now_ms()
                try:
                    result = tool_fn.invoke(tc["args"])
                except Exception as e:
                    elapsed = _now_ms() - t0
                    if tracer and span:
                        tracer.record_tool_call(tc["name"], elapsed, span)

                    error_detail = f"{type(e).__name__}: {e}"
                    tb_short = traceback.format_exc().strip().split("\n")[-3:]
                    error_msg = error_recovery_template.format(
                        error=error_detail, tool=tc["name"], args=tc["args"],
                    )
                    messages.append(ToolMessage(content=error_msg, tool_call_id=tc["id"]))
                    events.append(C.tool_use(tc["name"], tc["args"], result=error_detail, success=False).to_dict() | {"worker": worker_type})

                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        messages.append(SystemMessage(
                            content=f"已连续失败 {consecutive_failures} 次。请停止重试，直接向用户说明情况。"
                        ))
                        events.append(C.error(f"连续失败 {consecutive_failures} 次，终止重试").to_dict() | {"worker": worker_type})
                    continue

                if tracer and span:
                    tracer.record_tool_call(tc["name"], _now_ms() - t0, span)

                raw_result = str(result)
                parsed = ToolResult.parse(raw_result)

                _, ctx_after = hook_manager.trigger("after_tool_call", tool=tc["name"], args=tc["args"], result=parsed.content)
                display_result = ctx_after.get("result", parsed.content)

                if not parsed.success:
                    error_msg = error_recovery_template.format(
                        error=parsed.error, tool=tc["name"], args=tc["args"],
                    )
                    messages.append(ToolMessage(content=error_msg, tool_call_id=tc["id"]))
                    events.append(C.tool_use(tc["name"], tc["args"], result=parsed.error[:100], success=False).to_dict() | {"worker": worker_type})
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        messages.append(SystemMessage(
                            content=f"已连续失败 {consecutive_failures} 次。请停止重试，直接向用户说明情况。"
                        ))
                        events.append(C.error(f"连续失败 {consecutive_failures} 次，终止重试").to_dict() | {"worker": worker_type})
                    continue

                consecutive_failures = 0

                obs_preview = display_result[:200] + "..." if len(display_result) > 200 else display_result
                events.append(C.tool_use(tc["name"], tc["args"], result=obs_preview, success=True).to_dict() | {"worker": worker_type})

                messages.append(ToolMessage(content=display_result, tool_call_id=tc["id"]))

            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                t0 = _now_ms()
                final_response = worker_llm.invoke(messages)
                if tracer and span:
                    tracer.record_llm_call(model_name, _now_ms() - t0, span)
                messages.append(final_response)
                break

        if tracer and span:
            tracer.end_span(span)

        final_content = messages[-1].content if messages[-1].content else ""

        consultation_reqs = []
        if enable_consultation and final_content:
            from agent.core.negotiation import parse_consultation_requests
            final_content, consultation_reqs = parse_consultation_requests(
                task["id"], worker_type, final_content,
            )

        result_dict = {
            "results": [{
                "task_id": task["id"],
                "type": worker_type,
                "query": task["query"],
                "tools_used": task_tool_names,
                "output": final_content,
            }],
            "completed_task_ids": [task["id"]],
            "stream_events": events,
        }
        if consultation_reqs:
            result_dict["consultation_requests"] = consultation_reqs
        return result_dict

    return worker_node
