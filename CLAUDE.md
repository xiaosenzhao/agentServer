# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LangGraph-based outbound (外投) agent for Amap (高德地图). Serves operations/product teams for campaign analysis, audience targeting, content generation, and data queries. Written in Chinese for end-user facing prompts and tool descriptions. Supports multimodal input (text + images) and rich structured output (10 ContentPart types).

## Commands

```bash
# Setup (uses uv if available, otherwise pip)
uv sync                          # install dependencies
uv sync --extra dev              # install test dependencies (pytest)
cp .env.example .env             # then fill in API keys

# Run
./start.sh cli alice             # CLI with user_id
./start.sh tui alice             # TUI debug client
./start.sh server                # FastAPI server on :8000
.venv/bin/python cli.py --user alice --session test1   # CLI with explicit session
.venv/bin/python tui.py --user alice --session debug1  # TUI with explicit session
.venv/bin/python server.py       # server with hot reload

# Tests
.venv/bin/python -m pytest tests/ -v                   # run all tests
.venv/bin/python -m pytest tests/test_hooks.py -v      # run specific module

# Skill administration
python skill_admin.py hash skills/amap_notify          # compute skill hash
python skill_admin.py verify skills/amap_notify        # verify against whitelist
python skill_admin.py list                              # list whitelist entries
python skill_admin.py register skills/my_skill         # register new skill

# Optional storage backends
uv sync --extra redis            # Redis support
uv sync --extra opensearch       # OpenSearch support
uv sync --extra all-storage      # all backends
```

## Architecture

**Pipeline:** `prepare_input → intent_classifier → router → [plan or wave_dispatch] → workers → [negotiate] → aggregator → maybe_summarize`

```
intent_classifier → router → [needs_plan?]
                               ├─ true  → planner → END (wait for confirm)
                               └─ false → wave_dispatch ⇄ wave_check (loop until all waves done)
                                                            → [has consultations?]
                                                               ├─ yes → negotiate → aggregator → END
                                                               └─ no  → aggregator → END
```

Key flow in `core/graph.py`:
1. `prepare_input` — injects system prompt + summary + long-term memory retrieval via `ContextManager`
2. `intent_classifier` (`core/intent.py`) — lightweight LLM call classifying intents (data_query/strategy/content/general) and complexity (simple/composite), feeds into router as constraint
3. `router` — decomposes request into sub-tasks JSON with `depends_on` fields, sets `needs_plan` for complex tasks. Can propose dynamic workers for unmatched task types.
4. `planner` (`core/planner.py`) — for complex tasks, generates markdown plan with `confirm` ContentPart, waits for user confirmation
5. `wave_dispatch` — dispatches tasks in dependency waves: ready tasks (deps satisfied) run in parallel, results injected into next wave's queries, loops via `wave_check`. Unknown worker types route to `worker_dynamic`.
6. Workers — ReAct loop (max 5 iterations) with tool error recovery: exception catch → `ToolResult.parse()` success check → consecutive failure circuit breaker. Workers can add `[CONSULT:worker_type]` markers for cross-domain consultation.
7. `negotiate` (`core/negotiation.py`) — if any worker requested consultation, invokes target worker for review and merges supplementary results
8. `aggregator` — merges multi-worker results via LLM
9. `maybe_summarize` — compresses old turns + extracts key facts into long-term memory via `_extract_memory()`
10. All nodes wrapped with `_wrap_node()` error boundary; graph execution wrapped with `stream_with_timeout()` / `run_with_timeout()`

**State** (`AgentState` in `core/state.py`): `messages`, `summary`, `turn_count`, `sub_tasks`, `results`, `completed_task_ids`, `intents`, `plan`, `plan_tasks`, `needs_plan`, `stream_events`, `consultation_requests`

### Module Structure

Dependencies flow strictly downward — no reverse imports allowed.

```
config.py                ← leaf node, all modules may depend on it
  ↑
llm/                     ← LLM abstraction (create_llm, resolve_llm)
  ↑
memory/                  ← persistent storage (MemoryStore ABC + backends)
  ↑
rag/                     ← document store + SQL retriever
  ↑
hooks/                   ← event middleware + approval handler
  ↑
skills/                  ← skill loading from local/git hubs
  ↑
context/                 ← conversation window management + summarization + memory injection
  ↑
tools/                   ← ToolRegistry + domain tools + ToolResult protocol + scheduler engine
  ↑
core/                    ← graph orchestration + intent + planner + content types + multimodal
```

- **`core/`** — graph construction, state, intent classifier, router, planner, workers, aggregator, negotiation, prompt management, error types, tracing, content part protocol, multimodal message handling. Router, workers, aggregator etc. receive `ToolRegistry`, `HookManager`, and `PromptManager` via constructor injection.
- **`core/content.py`** — 10 rich ContentPart types: text, image_url, code, table, thinking, tool_use, error, choices, confirm, progress, citation. Builder functions + `to_dict()` serialization.
- **`core/multimodal.py`** — `build_multimodal_message()`, `extract_text()`, `extract_images()`, `format_ai_content()`, `load_image()` (file/URL/base64).
- **`tools/result.py`** — `ToolResult` protocol: all tools return `ToolResult.ok(data)` or `ToolResult.fail(error)` serialized. Worker uses `ToolResult.parse()` for success/failure detection.
- **`llm/`** — `create_llm()` / `resolve_llm()` factory. Supports openai, anthropic, deepseek, qwen providers.
- **`tools/`** — `ToolRegistry` class in `registry.py`, domain tools split by file. MCP client and sub-agent tools also live here. Scheduler engine at `tools/scheduler/`.
- **`context/`** — `ContextManager` handles message windowing, summary compression, and long-term memory injection (`search_memory` → SystemMessage).
- **`memory/`** — pluggable backends (local_file, redis, opensearch, chroma) implementing `MemoryStore` ABC. Stores sessions + long-term memories.
- **`rag/`** — ChromaDB document store with PDF/DOCX/PPTX ingestion, plus LLM-powered Text-to-SQL retriever. search_docs returns citation metadata.
- **`core/negotiation.py`** — Agent-to-agent consultation: `parse_consultation_requests()` extracts `[CONSULT:worker]` markers from worker output, `create_negotiation_node()` invokes target worker for review.
- **`core/prompts.py`** — `PromptManager` loads versioned YAML prompts from `prompts/` dir. `get(key)`, `render(key, **vars)`, `version(key)`. Falls back to hardcoded defaults.
- **`core/errors.py`** — `AgentTimeoutError`, `AgentExecutionError`, `WorkerError`. Caught by `_wrap_node()` error boundary and entrypoints.
- **`hooks/`** — `HookManager` event system + built-in hooks (approval, audit, rate limiting, data masking, input sanitizer). Approval handler also lives here.
- **`skills/`** — loadable capability packages from `skill.yaml` + `tools.py`. Loaded from local or git hubs. Whitelist enforcement via `security.py` (name + version + SHA-256 hash verification).

### Key Protocols

- **ToolResult** (`tools/result.py`): tools serialize via `ToolResult.ok(data).serialize()` / `ToolResult.fail(error).serialize()`. Marker-based format (`##TOOL_RESULT##` + JSON). Backward compatible: raw strings from unadapted tools parse as `success=True`.
- **ContentPart** (`core/content.py`): all agent output uses typed parts. Clients render by `type` field. Stream events also use ContentPart format.
- **Multimodal messages**: `HumanMessage.content` can be `str` (text-only) or `list[dict]` (text + image_url parts). `extract_text()` / `extract_images()` helpers handle both formats.

### Configuration

All configuration lives in `config.yaml` (loaded as Pydantic models in `src/agent/config.py`). Each component (router, workers) can override the global LLM provider. Supported LLM providers: openai, anthropic, deepseek, qwen — the latter two use OpenAI-compatible endpoints. `context.memory_top_k` controls how many long-term memories are injected. LLM prompts live in `prompts/*.yaml` (loaded by `PromptManager`). Timeout settings in `timeout.*`. Dynamic worker limits in `dynamic_workers.*`. Skill whitelist in `skills.whitelist.*`.

### Entrypoints

- `cli.py` — interactive terminal with streaming output, image input via file paths, ANSI-colored content part rendering
- `tui.py` — Textual TUI with three panels (Chat/Debug/State), rich content rendering, modal approval dialog
- `server.py` — FastAPI with `/chat` (sync, multimodal request/response), `/chat/stream` (SSE with step + message events), session management, and `/health`

All entrypoints add `src/` to `sys.path` directly; the package is imported as `agent.*` (not `src.agent.*`).
