#!/usr/bin/env python3
"""Interactive CLI chat with the outbound agent."""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import re

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from agent.config import load_config
from agent.core.errors import AgentTimeoutError, AgentExecutionError
from agent.core.graph import build_graph, stream_with_timeout
from agent.core.multimodal import build_multimodal_message, is_image_path
from agent.core.tracing import Tracer, set_tracer
from agent.hooks.approval import CLIApprovalHandler, set_approval_handler
from agent.memory import create_store


_C = "\033["
_RESET = f"{_C}0m"


def _print_stream_event(evt: dict):
    t = evt.get("type", "")
    worker = evt.get("worker", "")
    w_tag = f"[{worker}] " if worker else ""

    if t == "thinking":
        print(f"{_C}33m  [Thought] {w_tag}{evt.get('text', '')[:200]}{_RESET}")
    elif t == "tool_use":
        tool = evt.get("tool", "")
        args = evt.get("args", {})
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else ""
        result = evt.get("result", "")
        ok = evt.get("success")
        if result:
            status = f"{_C}32m✓{_RESET}" if ok else f"{_C}31m✗{_RESET}"
            preview = result[:150] + "..." if len(result) > 150 else result
            print(f"{_C}36m  [Tool] {w_tag}{tool}({args_str}) {status} {preview}{_RESET}")
        else:
            print(f"{_C}36m  [Tool] {w_tag}{tool}({args_str}){_RESET}")
    elif t == "error":
        print(f"{_C}31m  [Error] {w_tag}{evt.get('text', '')}{_RESET}")
    elif t == "progress":
        cur = evt.get("current", 0)
        total = evt.get("total", 0)
        label = evt.get("label", "")
        bar = f"[{'█' * cur}{'░' * (total - cur)}]" if total else ""
        print(f"{_C}35m  [Progress] {label} {bar} {cur}/{total}{_RESET}")
    elif t == "text":
        print(f"  {evt.get('text', '')}")
    elif t == "code":
        lang = evt.get("language", "")
        print(f"{_C}90m  ```{lang}{_RESET}")
        for line in (evt.get("code", "") or "").split("\n"):
            print(f"{_C}90m  {line}{_RESET}")
        print(f"{_C}90m  ```{_RESET}")
    elif t == "table":
        headers = evt.get("headers", [])
        rows = evt.get("rows", [])
        cap = evt.get("caption", "")
        if cap:
            print(f"  {cap}")
        if headers:
            print(f"  {' | '.join(headers)}")
            print(f"  {'-+-'.join('-' * len(h) for h in headers)}")
        for row in rows:
            print(f"  {' | '.join(str(c) for c in row)}")
    elif t == "citation":
        print(f"{_C}90m  [来源: {evt.get('source', '')}] {evt.get('content', '')[:100]}{_RESET}")
    elif t == "confirm":
        print(f"\n  {evt.get('question', '')}")
        cl = evt.get("confirm_label", "确认")
        rl = evt.get("reject_label", "取消")
        print(f"  → 输入「{cl}」确认，或「{rl}」取消\n")
    elif t == "choices":
        print(f"\n  {evt.get('question', '')}")
        for i, opt in enumerate(evt.get("options", []), 1):
            print(f"    {i}. {opt}")
        if evt.get("allow_custom"):
            print(f"    或直接输入自定义内容")
        print()
    else:
        print(f"  [{t}] {evt.get('text', evt.get('content', ''))}")


def print_routing(state):
    tasks = state.get("sub_tasks", [])
    results = state.get("results", [])

    if tasks:
        parallel = [t for t in tasks if not t.get("depends_on")]
        serial = [t for t in tasks if t.get("depends_on")]
        for t in parallel:
            tools_str = f" tools={t['tools']}" if t.get("tools") else ""
            print(f"  [Router] → {t['type']}: {t['query'][:50]}{tools_str}")
        if serial:
            print(f"  [Router] deferred: {[t['type'] for t in serial]}")

    for r in results:
        output = r["output"]
        if len(output) > 150:
            output = output[:150] + "..."
        tools_str = f" (tools: {r['tools_used']})" if r.get("tools_used") else ""
        print(f"  [Worker:{r['type']}]{tools_str} {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="User ID")
    parser.add_argument("--session", default="default", help="Session ID")
    parser.add_argument("--no-trace", action="store_true", help="Disable trace output")
    args = parser.parse_args()

    load_dotenv()
    config = load_config()
    set_approval_handler(CLIApprovalHandler())
    user_id = args.user
    session_id = args.session
    store = create_store(config)
    graph = build_graph(config, user_id=user_id, session_id=session_id, store=store)
    thread_config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}

    snapshot = graph.get_state(thread_config)
    restored = snapshot.values.get("messages", []) if snapshot.values else []

    print(f"Outbound Agent CLI  (provider={config.llm.provider}, model={config.llm.model})")
    print(f"User: {user_id}, Session: {session_id}, Checkpointer: {config.checkpointer.type}")
    if restored:
        turn = snapshot.values.get("turn_count", 0)
        print(f"Restored: {len(restored)} messages, {turn} turns")
    print("Type 'quit' or 'exit' to leave.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Bye!")
            break

        # Parse images: tokens that are image file paths or URLs
        tokens = user_input.split()
        images = [t for t in tokens if is_image_path(t) or t.startswith(("http://", "https://")) and any(t.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"))]
        text = " ".join(t for t in tokens if t not in images) or user_input
        if images:
            print(f"  [Image] {len(images)} image(s) attached")

        tracer = Tracer(user_id=user_id, session_id=session_id)
        set_tracer(tracer)
        tracer.start_trace(text)

        user_msg = build_multimodal_message(text, images if images else None)
        input_state = {"messages": [user_msg]}

        # Stream execution — print events in real time
        seen_events = 0
        result = {}
        try:
            for chunk in stream_with_timeout(graph, input_state, thread_config, config.timeout.graph_timeout):
                result = chunk
                events = result.get("stream_events", [])
                for evt in events[seen_events:]:
                    _print_stream_event(evt)
                seen_events = len(events)
        except AgentTimeoutError as e:
            print(f"\n{_C}31m  [Timeout] {e}{_RESET}")
            trace = tracer.end_trace(output="timeout")
            set_tracer(None)
            print(f"Agent: 抱歉，处理超时（{e.timeout_seconds}秒），请简化问题后重试。\n")
            continue
        except AgentExecutionError as e:
            print(f"\n{_C}31m  [Error] {e}{_RESET}")
            trace = tracer.end_trace(output="error")
            set_tracer(None)
            print(f"Agent: 抱歉，处理过程中出现错误，请重试。\n")
            continue
        except Exception as e:
            print(f"\n{_C}31m  [Error] {type(e).__name__}: {e}{_RESET}")
            trace = tracer.end_trace(output="error")
            set_tracer(None)
            print(f"Agent: 抱歉，系统出现异常，请重试。\n")
            continue

        print_routing(result)

        ai_message = result["messages"][-1]

        trace = tracer.end_trace(output=ai_message.content)
        set_tracer(None)

        if result.get("summary"):
            turn = result.get("turn_count", 0)
            print(f"  [Context] turn={turn}, summary={len(result['summary'])} chars")

        print(f"Agent: {ai_message.content}\n")

        if not args.no_trace:
            print(trace.summary())
            print()


if __name__ == "__main__":
    main()
