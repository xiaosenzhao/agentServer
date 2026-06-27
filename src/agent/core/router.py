from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.config import WorkerConfig
from agent.core.intent import INTENT_TO_WORKER
from agent.core.multimodal import extract_text, extract_images
from agent.core.prompts import PromptManager
from agent.core.state import AgentState
from agent.core.tracing import get_tracer, _now_ms
from agent.tools.registry import ToolRegistry

_FALLBACK_ROUTER_PROMPT = """你是一个任务路由器。根据意图分类结果，将用户请求拆解为子任务，并为每个子任务选择需要的工具。

## 意图分类（前置分类器已识别）

{{intent_hint}}

请基于以上意图分类结果进行任务拆解，type 必须与意图对应的 Worker 一致。

## 可用的 Worker 类型

{worker_descriptions}

## 所有可用工具

{tool_descriptions}

## 输出格式

输出 JSON 对象（不要输出其他内容）：
```json
{{
  "needs_plan": false,
  "tasks": [
    {{"id": "t1", "type": "<worker_name>", "query": "具体要执行的子任务描述", "tools": ["tool_a", "tool_b"], "depends_on": []}}
  ]
}}
```

## 规则

1. type 必须是上面列出的 Worker 名称之一
2. tools 只选择该子任务**真正需要**的工具，不要多选。不需要工具时填空数组 []
3. 简单问题（如闲聊）只输出一个任务，tools 为 []
4. 复合请求拆成多个独立任务，没有依赖的任务会并行执行
5. 如果任务B需要任务A的结果才能执行，在 depends_on 中标注
6. query 字段要包含足够的上下文，让 Worker 能独立理解和执行
7. **needs_plan 规则**：当请求复杂度为 composite、或涉及 3 个及以上子任务、或包含跨域依赖链时，设 needs_plan 为 true。简单查询设为 false"""


def _build_worker_descriptions(workers: dict[str, WorkerConfig]) -> str:
    lines = []
    for name, cfg in workers.items():
        desc = cfg.system_prompt.split("\n")[0] if cfg.system_prompt else f"{name} worker"
        lines.append(f"- **{name}**: {desc}")
    return "\n".join(lines)


def create_router(
    llm: BaseChatModel,
    workers: dict[str, WorkerConfig],
    tool_registry: ToolRegistry,
    prompt_manager: PromptManager | None = None,
):
    worker_descriptions = _build_worker_descriptions(workers)
    tool_descriptions = tool_registry.descriptions()
    raw_template = (
        prompt_manager.get("router", _FALLBACK_ROUTER_PROMPT)
        if prompt_manager else _FALLBACK_ROUTER_PROMPT
    )
    router_prompt = raw_template.format(
        worker_descriptions=worker_descriptions,
        tool_descriptions=tool_descriptions,
    )
    worker_names = list(workers.keys())
    valid_tools = set(tool_registry.all_names())

    model_name = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

    def router_node(state: AgentState) -> dict:
        from agent.core.planner import is_plan_confirm

        tracer = get_tracer()
        span = tracer.start_span("router", "node") if tracer else None

        messages = state["messages"]
        last_msg = messages[-1]
        user_text = extract_text(last_msg)
        user_images = extract_images(last_msg)

        pending_plan_tasks = state.get("plan_tasks", [])
        if pending_plan_tasks and is_plan_confirm(user_text):
            if tracer and span:
                tracer.end_span(span)
            return {
                "sub_tasks": pending_plan_tasks,
                "plan_tasks": [],
                "plan": "",
                "needs_plan": False,
                "results": [],
            }

        intents_data = state.get("intents") or {}
        intent_labels = intents_data.get("intents", ["general"])
        complexity = intents_data.get("complexity", "simple")
        intent_summary = intents_data.get("summary", "")
        recommended_workers = list({INTENT_TO_WORKER.get(i, "general") for i in intent_labels})
        intent_hint = (
            f"意图: {', '.join(intent_labels)}\n"
            f"复杂度: {complexity}\n"
            f"概要: {intent_summary}\n"
            f"推荐 Worker: {', '.join(recommended_workers)}"
        )
        filled_prompt = router_prompt.replace("{{intent_hint}}", intent_hint)

        t0 = _now_ms()
        response = llm.invoke([
            SystemMessage(content=filled_prompt),
            HumanMessage(content=f"用户请求：{user_text}"),
        ])
        if tracer and span:
            tracer.record_llm_call(model_name, _now_ms() - t0, span)

        needs_plan = False
        try:
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            parsed = json.loads(content)

            if isinstance(parsed, dict):
                needs_plan = parsed.get("needs_plan", False)
                sub_tasks = parsed.get("tasks", [])
            else:
                sub_tasks = parsed

            for task in sub_tasks:
                if task.get("type") not in worker_names:
                    task["type"] = worker_names[0] if worker_names else "general"
                task["tools"] = [t for t in task.get("tools", []) if t in valid_tools]
                if user_images:
                    task["images"] = user_images
        except (json.JSONDecodeError, IndexError):
            fallback_type = worker_names[0] if worker_names else "general"
            sub_tasks = [{"id": "t1", "type": fallback_type, "query": user_text, "tools": [], "depends_on": []}]
            if user_images:
                sub_tasks[0]["images"] = user_images

        if tracer and span:
            tracer.end_span(span)

        return {
            "sub_tasks": sub_tasks,
            "needs_plan": needs_plan,
            "plan_tasks": [],
            "plan": "",
            "results": [],
        }

    return router_node
