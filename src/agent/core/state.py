from __future__ import annotations

import operator
from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str
    turn_count: int
    sub_tasks: list[dict]
    results: Annotated[list[dict], operator.add]
    completed_task_ids: Annotated[list[str], operator.add]
    # Intent classification
    intents: dict
    # Plan mode
    plan: str
    plan_tasks: list[dict]
    needs_plan: bool
    # Streaming
    stream_events: Annotated[list[dict], operator.add]
    # Agent negotiation
    consultation_requests: Annotated[list[dict], operator.add]
