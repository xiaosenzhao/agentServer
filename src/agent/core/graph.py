from __future__ import annotations

from langgraph.graph import START, END, StateGraph
from langgraph.types import Send

from langchain_core.messages import HumanMessage as HMsg

import concurrent.futures
import functools
import time

from langchain_core.messages import AIMessage

from agent.config import AppConfig, WorkerConfig, load_config
from agent.context import ContextManager
from agent.core.aggregator import create_aggregator
from agent.core.errors import AgentExecutionError, AgentTimeoutError
from agent.core.intent import create_intent_classifier
from agent.core.negotiation import create_negotiation_node
from agent.core.planner import create_planner
from agent.core.prompts import PromptManager
from agent.core.router import create_router
from agent.core.state import AgentState
from agent.core.workers import create_worker
from agent.hooks import setup_hooks
from agent.llm import create_llm, resolve_llm
from agent.memory import create_store
from agent.skills import SkillRegistry
from agent.tools import build_registry, init_rag_tools, init_scheduler_tools

DEFAULT_WORKERS: dict[str, WorkerConfig] = {
    "data": WorkerConfig(
        system_prompt="你是数据分析专家。负责查询和分析投放数据指标（ROI、CTR、CVR、DAU等）。直接给出数据结果，简洁准确。",
        tools=["get_campaign_data", "query_metrics", "query_database"],
    ),
    "strategy": WorkerConfig(
        system_prompt="你是投放策略专家。负责分析投放效果、给出优化建议、推荐人群圈选策略。建议要有数据支撑和业务逻辑。",
        tools=["analyze_roi", "suggest_audience", "search_docs", "query_database"],
    ),
    "content": WorkerConfig(
        system_prompt="你是内容创作专家。负责生成投放文案、推送模板，并进行内容审核。输出可直接使用的文案。",
        tools=["generate_copy", "review_content"],
    ),
    "general": WorkerConfig(
        system_prompt="你是智能助手。回答用户的通用问题，简洁友好。",
        tools=["get_weather", "search_poi", "get_current_time", "search_docs", "send_notification",
               "list_notifications", "create_scheduled_task", "list_scheduled_tasks", "delete_scheduled_task"],
    ),
}

_FALLBACK_MEMORY_EXTRACT_PROMPT = """分析以下对话的最后一轮，提取值得长期记住的用户偏好、业务背景或关键决策。

只提取**事实性信息**（如：用户负责的业务、关注的指标、常用的投放渠道、确认的策略决策等）。
不要提取临时性的问答内容。

如果没有值得记住的信息，只输出：无

如果有，每条一行，输出纯文本（不要编号、不要标点符号以外的格式）。"""


def create_checkpointer(config: AppConfig):
    cfg = config.checkpointer
    if cfg.type == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()
    if cfg.type == "file":
        from agent.core.checkpoint import FileCheckpointer
        return FileCheckpointer(cfg.path)
    raise ValueError(f"Unknown checkpointer type: {cfg.type}")


def build_graph(
    config: AppConfig | None = None,
    user_id: str = "default",
    session_id: str = "default",
    store=None,
    checkpointer=None,
):
    if config is None:
        config = load_config()

    prompt_manager = PromptManager(config.prompts.dir)

    default_llm = create_llm(config.llm)
    if store is None:
        store = create_store(config)
    if checkpointer is None:
        checkpointer = create_checkpointer(config)
    ctx = ContextManager(config.context, config.agent.system_prompt, store, prompt_manager)

    init_rag_tools(config, prompt_manager)
    init_scheduler_tools(config)

    tool_registry = build_registry()

    skill_registry = SkillRegistry()
    if config.skills:
        skill_registry.load_skills(config.skills)
        for tool in skill_registry.get_all_tools():
            tool_registry.register(tool)
        for t in skill_registry.get_approval_tools():
            if t not in config.approval.required_tools:
                config.approval.required_tools.append(t)

    hook_manager = setup_hooks(config)

    from agent.hooks.builtin import create_user_id_injection_hook
    hook_manager.register("before_tool_call", create_user_id_injection_hook(user_id))

    registered = hook_manager.list_hooks()
    if registered:
        print(f"Hooks: {registered}")

    worker_configs = config.workers if config.workers else DEFAULT_WORKERS
    worker_names = list(worker_configs.keys())

    router_llm = resolve_llm(config.router.llm, config.llm)
    intent_node = create_intent_classifier(router_llm, prompt_manager)
    router_node = create_router(router_llm, worker_configs, tool_registry, prompt_manager)
    aggregator_node = create_aggregator(default_llm, prompt_manager)
    planner_node = create_planner(default_llm, prompt_manager)

    worker_nodes = {}
    for wname, wcfg in worker_configs.items():
        w_llm = resolve_llm(wcfg.llm, config.llm)
        worker_nodes[wname] = create_worker(
            wname, wcfg, w_llm, tool_registry, hook_manager,
            prompt_manager, timeout_seconds=config.timeout.worker_timeout,
            enable_consultation=True,
            available_worker_types=list(worker_configs.keys()),
        )

    negotiate_node = create_negotiation_node(default_llm, worker_configs, prompt_manager)

    memory_extract_prompt = prompt_manager.get("memory_extract", _FALLBACK_MEMORY_EXTRACT_PROMPT)

    def prepare_input(state: AgentState) -> AgentState:
        prepared = ctx.prepare_messages(state["messages"], state.get("summary", ""), user_id=user_id)
        return {"messages": prepared}

    def route_after_router(state: AgentState) -> str:
        if state.get("needs_plan"):
            return "planner"
        return "dispatch"

    # ── Wave-based dispatch ──

    def wave_dispatch_node(state: AgentState) -> dict:
        from agent.core import content as C
        tasks = state.get("sub_tasks", [])
        completed = len(state.get("completed_task_ids", []))
        total = len(tasks)
        wave_num = completed + 1
        return {
            "stream_events": [C.progress(f"执行中 (wave {wave_num})", current=completed, total=total).to_dict()],
        }

    def dispatch_wave(state: AgentState) -> list[Send]:
        tasks = state.get("sub_tasks", [])
        completed = set(state.get("completed_task_ids", []))
        results = state.get("results", [])
        results_by_id = {r["task_id"]: r for r in results}

        sends = []
        for task in tasks:
            if task["id"] in completed:
                continue
            deps = task.get("depends_on", [])
            if deps and not all(d in completed for d in deps):
                continue

            t = dict(task)
            if deps:
                dep_outputs = [
                    f"[{results_by_id[d]['type']}] {results_by_id[d]['output']}"
                    for d in deps if d in results_by_id
                ]
                if dep_outputs:
                    t["query"] = f"{t['query']}\n\n前置任务结果:\n" + "\n".join(dep_outputs)

            node_name = f"worker_{t['type']}"
            if node_name not in [f"worker_{n}" for n in worker_names]:
                node_name = "worker_dynamic"
            sends.append(Send(node_name, {
                "current_task": t,
                "results": [],
                "completed_task_ids": [],
                "stream_events": [],
            }))
        return sends

    def route_after_wave(state: AgentState) -> str:
        tasks = state.get("sub_tasks", [])
        completed = set(state.get("completed_task_ids", []))
        pending = [t for t in tasks if t["id"] not in completed]
        if pending:
            return "dispatch"
        if state.get("consultation_requests"):
            return "negotiate"
        return "aggregate"

    def maybe_summarize(state: AgentState) -> AgentState:
        messages = state["messages"]
        summary = state.get("summary", "")
        turn_count = state.get("turn_count", 0) + 1

        _extract_memory(messages, user_id, store, default_llm, memory_extract_prompt)

        if ctx.needs_summary(messages):
            new_summary, trimmed = ctx.summarize(messages, summary, default_llm)
            return {
                "messages": trimmed,
                "summary": new_summary,
                "turn_count": turn_count,
            }

        return {"turn_count": turn_count}

    # ── Dynamic worker (catch-all for unknown types) ──

    dynamic_config = config.dynamic_workers
    _dynamic_created: set[str] = set()

    def dynamic_worker_node(state: dict) -> dict:
        task = state["current_task"]
        task_type = task.get("type", "dynamic")

        if not dynamic_config.enabled:
            from agent.core import content as C
            return {
                "results": [{
                    "task_id": task["id"],
                    "type": task_type,
                    "query": task["query"],
                    "tools_used": [],
                    "output": f"动态 Worker 未启用，无法处理类型为 '{task_type}' 的任务。",
                }],
                "completed_task_ids": [task["id"]],
                "stream_events": [C.error(f"动态Worker未启用: {task_type}").to_dict()],
            }

        if len(_dynamic_created) >= dynamic_config.max_dynamic_workers:
            fallback_name = worker_names[0] if worker_names else "general"
            fallback_cfg = worker_configs.get(fallback_name, WorkerConfig())
            w_llm = resolve_llm(fallback_cfg.llm, config.llm)
            tmp_worker = create_worker(
                fallback_name, fallback_cfg, w_llm, tool_registry, hook_manager,
                prompt_manager, timeout_seconds=config.timeout.worker_timeout,
            )
            return tmp_worker(state)

        _dynamic_created.add(task_type)

        dyn_prompt = task.get("system_prompt", f"你是 {task_type} 领域专家。根据用户请求给出专业回答。")
        task_tool_names = task.get("tools", [])
        if dynamic_config.allowed_tools:
            task_tool_names = [t for t in task_tool_names if t in dynamic_config.allowed_tools]

        dyn_cfg = WorkerConfig(system_prompt=dyn_prompt, tools=task_tool_names)
        w_llm = resolve_llm(None, config.llm)
        tmp_worker = create_worker(
            task_type, dyn_cfg, w_llm, tool_registry, hook_manager,
            prompt_manager, timeout_seconds=config.timeout.worker_timeout,
        )
        return tmp_worker(state)

    node_timeout = config.timeout.node_timeout

    def _wrap_node(fn, name: str):
        @functools.wraps(fn)
        def wrapped(state):
            try:
                return fn(state)
            except (AgentTimeoutError, AgentExecutionError):
                raise
            except Exception as e:
                from agent.core import content as C
                error_msg = f"节点 '{name}' 执行出错: {type(e).__name__}: {e}"
                print(f"  [Error] {error_msg}")
                return {
                    "messages": [AIMessage(content=f"抱歉，处理过程中出现错误：{type(e).__name__}")],
                    "stream_events": [C.error(error_msg).to_dict()],
                }
        return wrapped

    graph = StateGraph(AgentState)

    graph.add_node("prepare_input", _wrap_node(prepare_input, "prepare_input"))
    graph.add_node("intent_classifier", _wrap_node(intent_node, "intent_classifier"))
    graph.add_node("router", _wrap_node(router_node, "router"))
    graph.add_node("planner", _wrap_node(planner_node, "planner"))
    graph.add_node("wave_dispatch", wave_dispatch_node)
    for wname, wfunc in worker_nodes.items():
        graph.add_node(f"worker_{wname}", wfunc)
    graph.add_node("worker_dynamic", _wrap_node(dynamic_worker_node, "worker_dynamic"))
    graph.add_node("wave_check", lambda state: {})
    graph.add_node("negotiate", _wrap_node(negotiate_node, "negotiate"))
    graph.add_node("aggregator", _wrap_node(aggregator_node, "aggregator"))
    graph.add_node("maybe_summarize", _wrap_node(maybe_summarize, "maybe_summarize"))

    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "intent_classifier")
    graph.add_edge("intent_classifier", "router")
    graph.add_conditional_edges("router", route_after_router, {
        "planner": "planner",
        "dispatch": "wave_dispatch",
    })
    graph.add_conditional_edges("wave_dispatch", dispatch_wave)
    for wname in worker_nodes:
        graph.add_edge(f"worker_{wname}", "wave_check")
    graph.add_edge("worker_dynamic", "wave_check")
    graph.add_conditional_edges("wave_check", route_after_wave, {
        "dispatch": "wave_dispatch",
        "negotiate": "negotiate",
        "aggregate": "aggregator",
    })
    graph.add_edge("negotiate", "aggregator")
    graph.add_edge("planner", "maybe_summarize")
    graph.add_edge("aggregator", "maybe_summarize")
    graph.add_edge("maybe_summarize", END)

    return graph.compile(checkpointer=checkpointer)


def run_with_timeout(graph, input_state: dict, config: dict, timeout_seconds: int):
    """Run graph.invoke() with a timeout. Raises AgentTimeoutError on timeout."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(graph.invoke, input_state, config)
        try:
            return future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise AgentTimeoutError(timeout_seconds)


def stream_with_timeout(graph, input_state: dict, config: dict, timeout_seconds: int):
    """Yield chunks from graph.stream() with a timeout guard."""
    start = time.time()
    for chunk in graph.stream(input_state, config, stream_mode="values"):
        if time.time() - start > timeout_seconds:
            raise AgentTimeoutError(timeout_seconds)
        yield chunk


def _extract_memory(messages: list, user_id: str, store, llm, prompt: str) -> None:
    if len(messages) < 2:
        return
    last_human = next(
        (m.content for m in reversed(messages) if isinstance(m, HMsg)),
        None,
    )
    last_ai = messages[-1].content if messages and messages[-1].content else ""
    if not last_human or not last_ai:
        return

    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=f"用户: {last_human}\n助手: {last_ai[:500]}"),
        ])
        text = response.content.strip()
        if text and text != "无":
            for line in text.split("\n"):
                line = line.strip("- ").strip()
                if line and len(line) > 4:
                    store.save_memory(user_id, line)
    except Exception:
        pass
