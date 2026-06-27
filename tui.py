#!/usr/bin/env python3
"""TUI debug client for the outbound agent."""

import sys
import os
import argparse
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from rich.text import Text

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, RichLog, Static

from agent.config import load_config
from agent.core.graph import build_graph
from agent.core.multimodal import build_multimodal_message, is_image_path
from agent.core.tracing import Tracer, set_tracer
from agent.hooks.approval import ApprovalHandler, set_approval_handler
from agent.memory import create_store


# ── TUI Approval Handler ──


class TUIApprovalHandler(ApprovalHandler):
    """Approval handler that delegates to the TUI app's modal dialog."""

    def __init__(self):
        self._event = threading.Event()
        self._approved = False
        self._app = None

    def bind_app(self, app: "AgentTUI"):
        self._app = app

    def request_approval(self, tool_name: str, args: dict, context: str = "") -> bool:
        if self._app is None:
            return True
        self._event.clear()
        self._approved = False
        self._app.call_from_thread(
            self._app.push_screen,
            ApprovalScreen(tool_name, args, context, self),
        )
        self._event.wait()
        return self._approved

    def resolve(self, approved: bool):
        self._approved = approved
        self._event.set()


# ── Approval Modal Screen ──


class ApprovalScreen(ModalScreen):

    BINDINGS = [
        Binding("y", "approve", "Approve"),
        Binding("n", "reject", "Reject"),
        Binding("escape", "reject", "Reject"),
    ]

    DEFAULT_CSS = """
    ApprovalScreen {
        align: center middle;
    }
    #approval-dialog {
        width: 64;
        height: auto;
        max-height: 20;
        border: thick $warning;
        background: $surface;
        padding: 1 2;
    }
    #approval-title {
        text-align: center;
        text-style: bold;
        color: $warning;
        margin-bottom: 1;
    }
    #approval-detail {
        margin-bottom: 1;
        height: auto;
        max-height: 10;
    }
    #approval-buttons {
        height: 3;
        align: center middle;
    }
    #approval-buttons Button {
        margin: 0 2;
    }
    """

    def __init__(self, tool_name: str, args: dict, context: str, handler: TUIApprovalHandler):
        super().__init__()
        self.tool_name = tool_name
        self.tool_args = args
        self.tool_context = context
        self.handler = handler

    def compose(self) -> ComposeResult:
        detail_lines = [f"Tool: {self.tool_name}"]
        for k, v in self.tool_args.items():
            v_str = repr(v)
            if len(v_str) > 50:
                v_str = v_str[:50] + "..."
            detail_lines.append(f"  {k}: {v_str}")
        if self.tool_context:
            detail_lines.append(f"Context: {self.tool_context}")

        with Vertical(id="approval-dialog"):
            yield Static("⚠  APPROVAL REQUIRED", id="approval-title")
            yield Static("\n".join(detail_lines), id="approval-detail")
            with Horizontal(id="approval-buttons"):
                yield Button("Approve [y]", variant="success", id="btn-approve")
                yield Button("Reject [n]", variant="error", id="btn-reject")

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-approve":
            self.action_approve()
        else:
            self.action_reject()

    def action_approve(self):
        self.handler.resolve(True)
        self.dismiss()

    def action_reject(self):
        self.handler.resolve(False)
        self.dismiss()


# ── Main TUI App ──


class AgentTUI(App):

    CSS = """
    #main-area {
        height: 1fr;
    }
    #chat-panel {
        width: 3fr;
        border: solid $primary;
    }
    #right-side {
        width: 2fr;
    }
    #debug-panel {
        height: 1fr;
        border: solid $secondary;
    }
    #state-panel {
        height: 10;
        border: solid $accent;
    }
    #input-bar {
        height: 3;
        dock: bottom;
    }
    #msg-input {
        width: 1fr;
    }
    #send-btn {
        width: 10;
        min-width: 10;
    }
    .panel-title {
        text-style: bold;
        color: $text-muted;
        margin-bottom: 0;
    }
    """

    TITLE = "Outbound Agent TUI"
    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit"),
        Binding("ctrl+l", "clear_debug", "Clear Debug"),
    ]

    def __init__(self, user_id: str, session_id: str):
        super().__init__()
        self.user_id = user_id
        self.session_id = session_id

        load_dotenv()
        self.config = load_config()
        self.store = create_store(self.config)
        self.graph = build_graph(
            self.config,
            user_id=self.user_id,
            session_id=self.session_id,
            store=self.store,
        )
        self.thread_config = {"configurable": {"thread_id": f"{self.user_id}:{self.session_id}"}}

        self._approval_handler = TUIApprovalHandler()
        self._approval_handler.bind_app(self)
        set_approval_handler(self._approval_handler)

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-area"):
            with Vertical(id="chat-panel"):
                yield Static(" Chat", classes="panel-title")
                yield RichLog(id="chat-log", highlight=True, markup=True, wrap=True)
            with Vertical(id="right-side"):
                with Vertical(id="debug-panel"):
                    yield Static(" Debug", classes="panel-title")
                    yield RichLog(id="debug-log", highlight=True, markup=True, wrap=True)
                with Vertical(id="state-panel"):
                    yield Static(" State", classes="panel-title")
                    yield Static("", id="state-content")
        with Horizontal(id="input-bar"):
            yield Input(placeholder="Type your message...", id="msg-input")
            yield Button("Send", variant="primary", id="send-btn")
        yield Footer()

    def on_mount(self):
        self._refresh_state_panel()

        chat_log = self.query_one("#chat-log", RichLog)
        snapshot = self.graph.get_state(self.thread_config)
        restored = snapshot.values.get("messages", []) if snapshot.values else []
        if restored:
            turn = snapshot.values.get("turn_count", 0)
            chat_log.write(
                Text(f"  Restored {len(restored)} messages, {turn} turns\n",
                     style="dim italic")
            )

        debug_log = self.query_one("#debug-log", RichLog)
        debug_log.write(
            Text(f"  Provider: {self.config.llm.provider}, Model: {self.config.llm.model}\n"
                 f"  User: {self.user_id}, Session: {self.session_id}\n"
                 f"  Checkpointer: {self.config.checkpointer.type}\n",
                 style="dim")
        )

    def on_input_submitted(self, event: Input.Submitted):
        if event.input.id == "msg-input":
            self._handle_send()

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "send-btn":
            self._handle_send()

    def _handle_send(self):
        msg_input = self.query_one("#msg-input", Input)
        text = msg_input.value.strip()
        if not text:
            return
        msg_input.value = ""
        msg_input.disabled = True
        self.query_one("#send-btn", Button).disabled = True

        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write(Text(f"You: {text}", style="bold cyan"))
        chat_log.write("")

        self._run_agent(text)

    @work(thread=True)
    def _run_agent(self, user_input: str):
        tokens = user_input.split()
        images = [t for t in tokens if is_image_path(t)]
        text = " ".join(t for t in tokens if t not in images) or user_input

        tracer = Tracer(user_id=self.user_id, session_id=self.session_id)
        set_tracer(tracer)
        tracer.start_trace(text)

        user_msg = build_multimodal_message(text, images if images else None)
        input_state = {"messages": [user_msg]}

        seen_events = 0
        result = {}
        for snapshot in self.graph.stream(input_state, self.thread_config, stream_mode="values"):
            result = snapshot
            events = result.get("stream_events", [])
            for evt in events[seen_events:]:
                self.call_from_thread(self._display_stream_event, evt)
            seen_events = len(events)

        ai_message = result["messages"][-1]

        trace = tracer.end_trace(output=ai_message.content)
        set_tracer(None)

        self.call_from_thread(self._display_result, result, trace)

    def _display_stream_event(self, evt: dict):
        debug_log = self.query_one("#debug-log", RichLog)
        t = evt.get("type", "")
        worker = evt.get("worker", "")
        w_tag = f":{worker}" if worker else ""

        if t == "thinking":
            debug_log.write(Text(f"[Thought{w_tag}] {evt.get('text', '')[:200]}", style="italic yellow"))
        elif t == "tool_use":
            tool = evt.get("tool", "")
            args = evt.get("args", {})
            args_str = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else ""
            result = evt.get("result", "")
            ok = evt.get("success")
            if result:
                status = "✓" if ok else "✗"
                preview = result[:150] + "..." if len(result) > 150 else result
                style = "green" if ok else "red"
                debug_log.write(Text(f"[Tool{w_tag}] {tool}({args_str}) {status} {preview}", style=style))
            else:
                debug_log.write(Text(f"[Tool{w_tag}] {tool}({args_str})", style="cyan"))
        elif t == "error":
            debug_log.write(Text(f"[Error{w_tag}] {evt.get('text', '')}", style="bold red"))
        elif t == "progress":
            cur = evt.get("current", 0)
            total = evt.get("total", 0)
            label = evt.get("label", "")
            bar = f"{'█' * cur}{'░' * max(0, total - cur)}" if total else ""
            debug_log.write(Text(f"[Progress] {label} [{bar}] {cur}/{total}", style="magenta"))
        elif t == "code":
            lang = evt.get("language", "")
            debug_log.write(Text(f"```{lang}", style="dim"))
            for line in (evt.get("code", "") or "").split("\n"):
                debug_log.write(Text(f"  {line}", style="dim cyan"))
            debug_log.write(Text("```", style="dim"))
        elif t == "table":
            cap = evt.get("caption", "")
            if cap:
                debug_log.write(Text(cap, style="bold"))
            headers = evt.get("headers", [])
            rows = evt.get("rows", [])
            if headers:
                debug_log.write(Text(" | ".join(headers), style="bold"))
                debug_log.write(Text("-+-".join("-" * len(h) for h in headers), style="dim"))
            for row in rows:
                debug_log.write(Text(" | ".join(str(c) for c in row)))
        elif t == "citation":
            debug_log.write(Text(f"[来源: {evt.get('source', '')}] {evt.get('content', '')[:100]}", style="dim"))
        elif t == "confirm":
            debug_log.write(Text(f"[Confirm] {evt.get('question', '')}", style="bold yellow"))
        elif t == "choices":
            q = evt.get("question", "")
            opts = ", ".join(evt.get("options", []))
            debug_log.write(Text(f"[Choices] {q}: {opts}", style="yellow"))
        elif t == "text":
            debug_log.write(Text(evt.get("text", ""), style=""))
        else:
            debug_log.write(Text(f"[{t}{w_tag}] {evt.get('text', evt.get('content', ''))}"))

    def _display_result(self, result: dict, trace):
        chat_log = self.query_one("#chat-log", RichLog)
        debug_log = self.query_one("#debug-log", RichLog)

        # Debug: routing info
        tasks = result.get("sub_tasks", [])
        results = result.get("results", [])

        if tasks:
            for t in tasks:
                if not t.get("depends_on"):
                    tools_str = f" tools={t['tools']}" if t.get("tools") else ""
                    debug_log.write(
                        Text(f"[Router] → {t['type']}: {t['query'][:60]}{tools_str}",
                             style="yellow")
                    )
            deferred = [t for t in tasks if t.get("depends_on")]
            if deferred:
                debug_log.write(
                    Text(f"[Router] deferred: {[t['type'] for t in deferred]}", style="dim yellow")
                )

        for r in results:
            output = r["output"]
            if len(output) > 200:
                output = output[:200] + "..."
            tools_str = f" (tools: {r['tools_used']})" if r.get("tools_used") else ""
            debug_log.write(
                Text(f"[Worker:{r['type']}]{tools_str} {output}", style="green")
            )

        # Debug: trace info
        debug_log.write(Text(
            f"[Trace] total={trace.total_duration_ms:.0f}ms, "
            f"llm={trace.llm_calls}, tools={trace.tool_calls}",
            style="magenta"
        ))
        for span in trace.spans:
            debug_log.write(Text(
                f"  {span.name}: {span.duration_ms:.0f}ms", style="dim magenta"
            ))
            for child in span.children:
                debug_log.write(Text(
                    f"    └─ {child.name}: {child.duration_ms:.0f}ms", style="dim"
                ))
        debug_log.write("")

        # Chat: agent response
        ai_content = result["messages"][-1].content
        chat_log.write(Text("Agent:", style="bold green"))
        chat_log.write(ai_content)
        chat_log.write("")

        # Context summary hint
        if result.get("summary"):
            debug_log.write(Text(
                f"[Context] turn={result.get('turn_count', 0)}, "
                f"summary={len(result['summary'])} chars",
                style="dim blue"
            ))

        self._refresh_state_panel()

        # Re-enable input
        self.query_one("#msg-input", Input).disabled = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#msg-input", Input).focus()

    def _refresh_state_panel(self):
        state_widget = self.query_one("#state-content", Static)
        snapshot = self.graph.get_state(self.thread_config)
        vals = snapshot.values if snapshot.values else {}
        turn = vals.get("turn_count", 0)
        msg_count = len(vals.get("messages", []))
        summary_len = len(vals.get("summary", ""))
        lines = [
            f"  Turn: {turn}   Messages: {msg_count}   Summary: {summary_len} chars",
            f"  Provider: {self.config.llm.provider}   Model: {self.config.llm.model}",
            f"  Checkpointer: {self.config.checkpointer.type}   Session: {self.session_id}",
        ]
        state_widget.update("\n".join(lines))

    def action_clear_debug(self):
        self.query_one("#debug-log", RichLog).clear()


def main():
    parser = argparse.ArgumentParser(description="TUI debug client for the outbound agent")
    parser.add_argument("--user", required=True, help="User ID")
    parser.add_argument("--session", default="default", help="Session ID")
    args = parser.parse_args()

    app = AgentTUI(user_id=args.user, session_id=args.session)
    app.run()


if __name__ == "__main__":
    main()
