#!/usr/bin/env python3
"""FastAPI server for the outbound agent."""

import sys
import os
import asyncio
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from agent.auth import AuthUser, create_token, get_auth_user
from agent.config import load_config
from agent.core.errors import AgentTimeoutError, AgentExecutionError
from agent.core.graph import build_graph, create_checkpointer, run_with_timeout
from agent.core.multimodal import build_multimodal_message, extract_text, format_ai_content
from agent.core.tracing import Tracer, set_tracer
from agent.memory import create_store

load_dotenv()
config = load_config()
store = create_store(config)
checkpointer = create_checkpointer(config)

app = FastAPI(title="Outbound Agent API")

_graphs: dict = {}


def _get_graph(user_id: str, session_id: str):
    key = f"{user_id}:{session_id}"
    if key not in _graphs:
        _graphs[key] = build_graph(config, user_id=user_id, session_id=session_id, store=store, checkpointer=checkpointer)
    return _graphs[key]


# ── Request / Response models ──

class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    images: list[str] | None = None


class ContentPart(BaseModel):
    type: str
    # text / thinking / error
    text: str | None = None
    # image_url
    url: str | None = None
    # code
    language: str | None = None
    code: str | None = None
    # table
    headers: list[str] | None = None
    rows: list[list[str]] | None = None
    caption: str | None = None
    # tool_use
    tool: str | None = None
    args: dict | None = None
    result: str | None = None
    success: bool | None = None
    # choices
    question: str | None = None
    options: list[str] | None = None
    multi_select: bool = False
    allow_custom: bool = False
    # confirm
    confirm_label: str | None = None
    reject_label: str | None = None
    # progress
    label: str | None = None
    current: int | None = None
    total: int | None = None
    # citation
    source: str | None = None
    content: str | None = None


class ChatResponse(BaseModel):
    reply: list[ContentPart]
    user_id: str
    session_id: str
    turn_count: int = 0
    trace: dict | None = None


class SessionInfo(BaseModel):
    session_id: str
    turn_count: int = 0


# ── Chat endpoints ──

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, auth: AuthUser = Depends(get_auth_user)):
    user_id = auth.user_id
    session_id = req.session_id or str(uuid.uuid4())[:8]
    graph = _get_graph(user_id, session_id)
    thread_config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}

    tracer = Tracer(user_id=user_id, session_id=session_id)
    set_tracer(tracer)
    tracer.start_trace(req.message)

    user_msg = build_multimodal_message(req.message, req.images)

    try:
        result = await asyncio.to_thread(
            run_with_timeout, graph, {"messages": [user_msg]},
            thread_config, config.timeout.graph_timeout,
        )
    except AgentTimeoutError:
        set_tracer(None)
        raise HTTPException(status_code=504, detail=f"请求超时（{config.timeout.graph_timeout}秒）")
    except (AgentExecutionError, Exception) as e:
        set_tracer(None)
        raise HTTPException(status_code=500, detail=f"处理错误: {type(e).__name__}")

    ai_message = result["messages"][-1]

    trace = tracer.end_trace(output=extract_text(ai_message))
    set_tracer(None)

    return ChatResponse(
        reply=[ContentPart(**p) for p in format_ai_content(ai_message)],
        user_id=user_id,
        session_id=session_id,
        turn_count=result.get("turn_count", 0),
        trace=trace.to_dict(),
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, auth: AuthUser = Depends(get_auth_user)):
    import json as _json
    user_id = auth.user_id
    session_id = req.session_id or str(uuid.uuid4())[:8]
    graph = _get_graph(user_id, session_id)
    thread_config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}

    user_msg = build_multimodal_message(req.message, req.images)
    input_state = {"messages": [user_msg]}

    async def event_generator():
        seen_events = 0
        last_msg_id = None

        def _stream():
            return list(graph.stream(input_state, thread_config, stream_mode="values"))

        snapshots = await asyncio.to_thread(_stream)
        for snapshot in snapshots:
            events = snapshot.get("stream_events", [])
            for evt in events[seen_events:]:
                yield {"event": "step", "data": _json.dumps(evt, ensure_ascii=False)}
            seen_events = len(events)

            msgs = snapshot.get("messages", [])
            if msgs:
                last = msgs[-1]
                cur_id = id(last)
                if hasattr(last, "content") and last.content and cur_id != last_msg_id:
                    last_msg_id = cur_id
                    parts = format_ai_content(last)
                    yield {"event": "message", "data": _json.dumps(parts, ensure_ascii=False)}

    return EventSourceResponse(event_generator())


# ── Session management endpoints ──

@app.get("/sessions", response_model=list[SessionInfo])
async def list_sessions(auth: AuthUser = Depends(get_auth_user)):
    sessions = store.list_sessions(auth.user_id)
    return [SessionInfo(**s) for s in sessions]


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, auth: AuthUser = Depends(get_auth_user)):
    user_id = auth.user_id
    key = f"{user_id}:{session_id}"
    _graphs.pop(key, None)

    deleted = store.delete_session(user_id, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "user_id": user_id, "session_id": session_id}


# ── Dev: token generation (development only) ──

class TokenRequest(BaseModel):
    user_id: str
    role: str = "ops"


@app.post("/dev/token")
async def dev_create_token(req: TokenRequest):
    """Generate a JWT token for testing. Development only — disable in production."""
    token = create_token(req.user_id, req.role)
    return {"token": token, "user_id": req.user_id}


# ── Health ──

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "provider": config.llm.provider,
        "model": config.llm.model,
        "storage": config.storage.backend,
    }


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=config.server.host,
        port=config.server.port,
        reload=True,
    )
