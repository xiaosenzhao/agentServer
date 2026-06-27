# Amap Outbound Agent

基于 LangGraph 的智能外投（Outbound）Agent，服务于高德地图的运营和产品团队。帮助运营/产品人员高效完成投放策略分析、目标人群筛选、投放效果查询、数据报表生成、内容创作等工作。

## 目录

- [系统架构](#系统架构)
- [代码结构](#代码结构)
- [快速开始](#快速开始)
- [使用方式](#使用方式)
- [协议说明](#协议说明)
- [配置说明](#配置说明)
- [Skill 安全管理](#skill-安全管理)
- [开发指南](#开发指南)
- [测试](#测试)

---

## 系统架构

系统采用 **意图分类 → Router → 分波并行 Workers → Aggregator** 的流水线架构，基于 LangGraph `StateGraph` 构建。

![System Architecture](docs/architecture.drawio.png)

### 处理流程

![Request Flow](docs/request-flow.drawio.png)

**一次完整请求的执行步骤：**

1. 用户发送消息（支持文本 + 图片），系统从 MemoryStore 加载会话历史
2. **prepare_input** — 注入系统提示词 + 历史摘要 + 长期记忆检索，应用滑动窗口裁剪消息
3. **intent_classifier** — 轻量 LLM 调用，识别意图类别（data_query / strategy / content / general 等）和复杂度（simple / composite）
4. **Router** — 基于意图分类结果，将请求拆解为子任务 JSON，分配 worker 类型、工具和依赖关系
5. **Plan 模式判断** — 复杂任务（`needs_plan=true`）走 planner 节点生成执行计划，等待用户确认后再执行
6. **分波执行** — `wave_dispatch` 按依赖关系分波调度 Worker：无依赖的先并行，完成后将结果注入下一波依赖任务，循环直到全部完成
7. **Worker ReAct** — 每个 Worker 独立执行 ReAct 循环（最多 5 轮），具备工具纠错能力（异常捕获 + 结果校验 + 连续失败熔断）
8. **Aggregator** — 多个 Worker 结果时由 LLM 合并为连贯回答；单结果直接透传
9. **maybe_summarize** — 超过 `window_size` 轮时压缩历史为摘要，同时提取关键事实存入长期记忆
10. 最终回答以多模态 ContentPart 格式返回，会话状态持久化

### 图结构

```
START → prepare_input → intent_classifier → router → [needs_plan?]
                                                       ├─ true  → planner → maybe_summarize → END
                                                       └─ false → wave_dispatch → Send(workers/worker_dynamic) → wave_check → [pending?]
                                                                      ↑                                                         │
                                                                      └──────── yes (next wave) ────────────────────────────────┘
                                                                                                                                 │
                                                                                                     no → [has consultations?]
                                                                                                           ├─ yes → negotiate → aggregator → maybe_summarize → END
                                                                                                           └─ no  → aggregator → maybe_summarize → END
```

### Worker 体系

**四个静态 Worker：**

| Worker | 职责 | 工具集 |
|--------|------|--------|
| **data** | 数据查询和分析 | get_campaign_data, query_metrics, query_database |
| **strategy** | 投放策略和人群圈选 | analyze_roi, suggest_audience, search_docs, query_database |
| **content** | 文案生成和审核 | generate_copy, review_content |
| **general** | 通用问答和任务管理 | get_weather, search_poi, get_current_time, search_docs, scheduled_task 工具集 |

**动态 Worker：** Router 发现现有 Worker 无法匹配时，可自动创建临时 Worker（`worker_dynamic`），带独立 system_prompt 和工具集。受 `max_dynamic_workers`（默认 3）限制，任务完成后销毁。

**Agent 协商：** Worker 可在输出中添加 `[CONSULT:worker_type] 原因` 标记，请求另一个领域 Worker 审阅补充。协商结果自动合并到最终输出。

---

## 代码结构

![Module Structure](docs/module-structure.drawio.png)

依赖方向严格向下流动，禁止反向依赖。

```
amap-outbound-agent/
├── cli.py                    # CLI 交互入口（流式输出 + 图片输入）
├── tui.py                    # TUI 调试客户端（Textual 三面板布局）
├── server.py                 # FastAPI 服务端（多模态协议）
├── skill_admin.py            # Skill 白名单管理工具
├── start.sh                  # 启动脚本（cli / tui / server）
├── config.yaml               # 运行配置
├── pyproject.toml
│
├── prompts/                  # LLM Prompt 模板（版本化 YAML）
│   ├── intent_classifier.yaml
│   ├── router.yaml
│   ├── planner.yaml
│   ├── aggregator.yaml
│   ├── error_recovery.yaml
│   ├── memory_extract.yaml
│   ├── summarize.yaml
│   ├── text2sql.yaml
│   └── negotiation.yaml
│
├── src/agent/                # 主代码包
│   ├── config.py             # 集中配置模型（Pydantic）
│   │
│   ├── core/                 # 核心入口：图编排 + 执行引擎
│   │   ├── graph.py          #   StateGraph 构建 + 分波调度 + 动态Worker + 错误边界
│   │   ├── state.py          #   AgentState TypedDict
│   │   ├── intent.py         #   意图分类器（LLM 前置分类）
│   │   ├── router.py         #   路由节点（接收意图 + ToolRegistry 注入）
│   │   ├── planner.py        #   Plan 模式节点（生成计划 + 确认交互）
│   │   ├── workers.py        #   Worker 节点工厂（ReAct + 工具纠错 + 协商标记）
│   │   ├── aggregator.py     #   结果聚合节点
│   │   ├── negotiation.py    #   Agent 间协商节点
│   │   ├── prompts.py        #   PromptManager（加载 prompts/*.yaml）
│   │   ├── errors.py         #   AgentTimeoutError / AgentExecutionError / WorkerError
│   │   ├── content.py        #   ContentPart 富内容类型定义
│   │   ├── multimodal.py     #   多模态消息处理（图片加载 / 提取）
│   │   ├── checkpoint.py     #   FileCheckpointer
│   │   └── tracing.py        #   Tracer 链路追踪
│   │
│   ├── llm/                  # LLM 抽象层
│   │   └── __init__.py       #   create_llm() / resolve_llm()
│   │
│   ├── tools/                # 工具注册 + 定义
│   │   ├── registry.py       #   ToolRegistry 类
│   │   ├── result.py         #   ToolResult 统一返回协议
│   │   ├── general.py        #   通用域工具
│   │   ├── data.py           #   数据域工具
│   │   ├── strategy.py       #   策略域工具
│   │   ├── content.py        #   内容域工具
│   │   ├── rag_tools.py      #   RAG 检索工具（含 citation）
│   │   ├── scheduler_tools.py#   定时任务工具
│   │   ├── mcp.py            #   MCP 协议客户端
│   │   ├── sub_agents.py     #   外部 Agent 调用（HTTP / A2A）
│   │   └── scheduler/        #   调度引擎（Redis / SchedulerX）
│   │
│   ├── context/              # 对话上下文管理
│   │   └── manager.py        #   消息窗口 + 摘要压缩 + 长期记忆注入
│   │
│   ├── memory/               # 持久化存储
│   │   ├── base.py           #   MemoryStore ABC
│   │   ├── local_file.py     #   本地文件存储
│   │   ├── redis_store.py    #   Redis（含向量搜索）
│   │   ├── opensearch_store.py#  OpenSearch
│   │   └── chroma_store.py   #   Chroma 向量数据库
│   │
│   ├── rag/                  # RAG 知识检索
│   │   ├── document_store.py #   ChromaDB 文档存储（PDF/DOCX/PPTX）
│   │   ├── sql_retriever.py  #   LLM Text-to-SQL
│   │   └── ingest.py         #   文档导入 CLI
│   │
│   ├── hooks/                # 事件钩子
│   │   ├── manager.py        #   HookManager 事件系统
│   │   ├── builtin.py        #   内置钩子实现
│   │   └── approval.py       #   人工审批处理
│   │
│   └── skills/               # 技能加载 + 安全
│       ├── skill.py          #   Skill 数据结构
│       ├── loader.py         #   从 local/git hub 加载
│       ├── registry.py       #   SkillRegistry（含白名单校验）
│       └── security.py       #   白名单 + SHA-256 完整性校验
│
├── skills/                   # 外部 Skill 开发目录
│   └── amap_notify/          #   通知工具 Skill 示例
│
├── tests/                    # 测试套件（pytest）
│   ├── conftest.py           #   MockLLM / MockStore / 共享 fixtures
│   ├── test_tool_result.py
│   ├── test_content.py
│   ├── test_multimodal.py
│   ├── test_config.py
│   ├── test_context_manager.py
│   ├── test_hooks.py
│   ├── test_tool_registry.py
│   ├── test_memory_store.py
│   ├── test_prompts.py
│   ├── test_intent.py
│   ├── test_router.py
│   ├── test_workers.py
│   ├── test_negotiation.py
│   ├── test_dynamic_workers.py
│   ├── test_errors.py
│   └── test_skill_security.py
│
├── data/                     # 运行时数据
│   ├── storage/              #   会话持久化
│   └── docs/                 #   RAG 知识库文档
│
└── docs/                     # 项目文档和架构图
```

---

## 快速开始

### 环境要求

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/)（推荐）或 pip

### 安装

```bash
# 克隆项目
git clone <repo-url> && cd amap-outbound-agent

# 安装依赖（推荐使用 uv）
uv sync

# 或使用 pip
python3 -m venv .venv && .venv/bin/pip install -e .

# 配置 API Key
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 可选存储后端

```bash
uv sync --extra redis         # Redis 存储支持
uv sync --extra opensearch    # OpenSearch 支持
uv sync --extra all-storage   # 所有后端
```

---

## 使用方式

### 1. CLI 交互模式

终端对话，支持流式输出和图片输入：

```bash
./start.sh cli alice                     # 指定 user_id
.venv/bin/python cli.py --user alice --session test1   # 指定 session
.venv/bin/python cli.py --user alice --no-trace        # 关闭 trace 输出
```

图片输入：在消息中直接附加文件路径或 URL：

```
You: 分析这张投放效果图 /tmp/report.png
You: 这个图表的趋势怎么样 https://example.com/chart.png
```

### 2. TUI 调试模式

Textual 三面板布局，适合开发调试：

```bash
./start.sh tui alice
.venv/bin/python tui.py --user alice --session debug1
```

| 面板 | 内容 |
|------|------|
| Chat（左） | 用户消息 + Agent 回复 |
| Debug（右上） | 意图分类、Router 决策、Worker ReAct 步骤（Thought/Tool/Error）、Trace 耗时、分波进度 |
| State（右下） | turn_count、消息数、摘要长度、当前模型 |

快捷键：`Ctrl+L` 清空 Debug 面板，`Ctrl+C` 退出。

### 3. API 服务模式

FastAPI 服务，JWT 认证 + 多模态协议：

```bash
./start.sh server
# 或
.venv/bin/python server.py     # 支持热重载
```

#### 认证

所有 API 接口（除 `/health` 和 `/dev/token`）需要 JWT 认证。用户身份从 token 中解析，不再由请求体传入。

```bash
# 1. 获取测试 token（仅开发环境）
TOKEN=$(curl -s -X POST http://localhost:8000/dev/token \
  -H "Content-Type: application/json" \
  -d '{"user_id": "alice", "role": "ops"}' | jq -r .token)

# 2. 使用 token 访问 API
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "查询上周北京的投放ROI"}'
```

> **安全说明**：代码中 `_DEV_SECRET_KEY` 是测试用常量，仅限本地开发。生产环境必须通过环境变量 `JWT_SECRET_KEY` 设置独立密钥。后续将支持 RS256 公私钥方案。

#### API 接口

| 方法 | 路径 | 认证 | 说明 |
|------|------|------|------|
| POST | `/chat` | 需要 | 同步对话，返回多模态回复 |
| POST | `/chat/stream` | 需要 | SSE 流式对话（step + message 事件） |
| GET | `/sessions` | 需要 | 列出当前用户的会话 |
| DELETE | `/sessions/{session_id}` | 需要 | 删除会话 |
| POST | `/dev/token` | 不需要 | 签发测试 token（仅开发环境） |
| GET | `/health` | 不需要 | 健康检查 |

**请求示例：**

```bash
# 纯文本对话
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "查询上周北京的投放ROI"}'

# 带图片对话
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "分析这张图", "images": ["data:image/png;base64,iVBOR..."]}'

# 流式对话
curl -N http://localhost:8000/chat/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "帮我分析一下上周的投放效果"}'
```

### 4. RAG 文档导入

将业务文档导入到 RAG 知识库，供 `search_docs` 工具检索：

```bash
# 导入单个文件
.venv/bin/python src/agent/rag/ingest.py --collection manual --source data/docs/manual/guide.pdf

# 导入整个目录（支持 PDF/DOCX/PPTX/MD/TXT）
.venv/bin/python src/agent/rag/ingest.py --collection report --source data/docs/report/
```

---

## 协议说明

### 请求格式

```bash
# Header
Authorization: Bearer <jwt_token>    # user_id 从 token 解析

# Body
{
  "session_id": "s1",                # 可选，不传则自动生成
  "message": "分析这张投放效果图",
  "images": ["data:image/png;base64,..."]  # 可选
}
```

`images` 支持三种格式：base64 data URI、HTTP URL、本地文件路径（仅 CLI/TUI）。

### 响应格式

响应 `reply` 是 `ContentPart` 数组，每个 part 有不同的 `type`：

```json
{
  "reply": [
    {"type": "text", "text": "ROI分析结果如下："},
    {"type": "table", "headers": ["城市", "ROI", "环比"], "rows": [["北京", "1.82", "+5%"]]},
    {"type": "citation", "source": "guide.pdf", "content": "参考操作手册第三章..."}
  ],
  "user_id": "alice",
  "session_id": "s1",
  "turn_count": 3
}
```

### ContentPart 类型

| type | 字段 | 说明 |
|------|------|------|
| `text` | `text` | 普通文本 / Markdown |
| `image_url` | `url` | 图片（base64 data URI） |
| `code` | `code`, `language` | 代码块（如 SQL 查询） |
| `table` | `headers`, `rows`, `caption` | 结构化表格 |
| `thinking` | `text` | LLM 推理过程（可折叠） |
| `tool_use` | `tool`, `args`, `result`, `success` | 工具调用记录 |
| `error` | `text` | 错误信息 |
| `choices` | `question`, `options`, `multi_select`, `allow_custom` | 选项选择 |
| `confirm` | `question`, `confirm_label`, `reject_label` | 确认交互 |
| `progress` | `label`, `current`, `total` | 进度指示 |
| `citation` | `source`, `content` | 引用来源 |

### SSE 流式事件

`/chat/stream` 推送两种事件：

- `event: step` — 中间执行步骤（ContentPart JSON），包括 thinking、tool_use、progress 等
- `event: message` — 最终回复（ContentPart 数组 JSON）

### 工具返回协议

所有工具使用 `ToolResult` 统一返回格式（`tools/result.py`）：

```python
# 成功
return ToolResult.ok("ROI=1.82").serialize()

# 失败 — Worker 自动触发纠错流程
return ToolResult.fail("数据库未配置").serialize()
```

Worker 通过 `ToolResult.parse()` 读取 `success` 字段判断成功/失败，不再依赖关键词匹配。

---

## 配置说明

所有配置集中在 `config.yaml`，核心配置项：

### LLM 提供商

```yaml
llm:
  provider: openai          # openai | anthropic | deepseek | qwen
  model: gpt-4o-mini
  temperature: 0.7
```

支持为 Router 和每个 Worker 独立配置 LLM：

```yaml
router:
  llm:
    provider: openai
    model: gpt-4o-mini
    temperature: 0

workers:
  data:
    llm:
      provider: deepseek
      model: deepseek-chat
```

### 上下文与记忆

```yaml
context:
  window_size: 10          # 保留最近 N 轮对话
  max_summary_tokens: 500  # 摘要最大字数
  memory_top_k: 3          # 检索长期记忆条数
```

### 人工审批

```yaml
approval:
  enabled: true
  required_tools:
    - query_database       # 需要人工确认的工具
```

### 事件钩子

```yaml
hooks:
  enabled: true
  on_input: [input_sanitizer]
  before_tool_call: [approval_check]
  after_tool_call: [audit_log]
```

内置钩子：`approval_check`（审批）、`rate_limiter`（限流）、`audit_log`（审计）、`data_masking`（脱敏）、`input_sanitizer`（输入过滤）。

### Prompt 模板管理

所有 LLM prompt 从 `prompts/` 目录加载，支持版本化管理，修改 prompt 无需改代码：

```yaml
prompts:
  dir: prompts               # prompt YAML 文件目录
```

每个 prompt 文件格式：

```yaml
# prompts/intent_classifier.yaml
version: "1.0"
description: "意图分类器"
template: |
  你是意图分类器。根据用户输入...
```

代码通过 `PromptManager` 读取，找不到 YAML 文件时自动回退到内置默认值：

```python
prompt_manager.get("intent_classifier")           # 获取模板
prompt_manager.render("router", intent_hint="...") # 渲染变量
prompt_manager.version("intent_classifier")        # 查看版本
prompt_manager.list_prompts()                      # 列出所有 prompt 及版本
```

### 超时与错误处理

```yaml
timeout:
  graph_timeout: 300         # 整个 graph 执行超时（秒）
  node_timeout: 120          # 单节点超时（秒）
  worker_timeout: 60         # 单 Worker ReAct 循环超时（秒）
```

- **Graph 级别**：`stream_with_timeout()` / `run_with_timeout()` 包裹整个执行流，超时抛出 `AgentTimeoutError`
- **Worker 级别**：ReAct 循环内检查已用时间，超时返回部分结果
- **节点级别**：`_wrap_node()` 装饰器捕获异常，返回友好错误消息，不中断整个 graph
- **入口层**：CLI 显示超时/错误提示并继续，Server 返回 504（超时）/ 500（错误）

### 动态 Worker

```yaml
dynamic_workers:
  enabled: true
  max_dynamic_workers: 3     # 每次请求最多创建的动态 Worker
  max_total_workers: 8       # 静态 + 动态 Worker 上限
  # allowed_tools: []        # 动态 Worker 可用工具白名单（空=全部）
```

Router 发现现有 Worker 类型无法匹配子任务时，可创建临时 Worker。动态 Worker 从 task 的 `system_prompt` 字段获取角色设定，超过 `max_dynamic_workers` 限制时回退到最接近的静态 Worker。

### 存储后端

```yaml
storage:
  backend: local_file      # local_file | redis | opensearch | chroma
```

### MCP 外部工具

```yaml
mcp_servers:
  filesystem:
    transport: stdio
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
```

### 外部 Agent 协作

```yaml
sub_agents:
  data_analyst:
    mode: agent_as_tool     # HTTP POST 调用
    endpoint: http://localhost:8001/chat
  crowd_selector:
    mode: a2a               # Google A2A 协议
    url: http://localhost:9001
```

---

## Skill 安全管理

### 白名单机制

生产环境中，只有白名单内的 Skill 才允许加载执行。白名单通过名称 + 版本 + SHA-256 hash 三重校验，防止未授权 Skill 加载和已审核 Skill 被篡改。

```yaml
# config.yaml
skills:
  whitelist:
    enforce: true              # true=强制拦截 | false=仅告警（开发阶段）
    entries:
      - name: amap_notify
        version: "1.0.0"
        hash: "ae451e35b4d3..."
```

### 校验流程

```
enabled 列表中的 skill
       │
       ▼
  白名单名称检查 ──→ 不在白名单 → 拒绝 + 日志告警
       │
       ▼
  版本号校验 ──────→ 版本不匹配 → 拒绝
       │
       ▼
  SHA-256 校验 ───→ hash 不匹配（代码被篡改）→ 拒绝
       │
       ▼
     加载执行
```

### 管理工具 `skill_admin.py`

```bash
# 计算 skill 的 hash（开发完新 skill 后执行）
python skill_admin.py hash skills/my_new_skill

# 注册到白名单（自动写入 config.yaml）
python skill_admin.py register skills/my_new_skill

# 校验 skill 是否匹配当前白名单
python skill_admin.py verify skills/my_new_skill

# 查看当前白名单
python skill_admin.py list
```

### 典型运维流程

```bash
# 1. 开发者完成 skill 开发和测试
cd skills/my_new_skill && vim tools.py

# 2. 运维/安全团队审核代码后，生成 hash 并注册
python skill_admin.py register skills/my_new_skill

# 3. 在 config.yaml 的 enabled 列表中启用
# skills.enabled: [amap_notify, my_new_skill]

# 4. 部署后，系统加载时自动校验
# [Security] ALLOWED: skill 'my_new_skill' v1.0.0 (3 tools)

# 5. 如果 skill 被篡改，系统自动拦截
# [Security] BLOCKED: skill 'my_new_skill' hash mismatch: whitelist=ae45..., actual=f3c2...
```

### 开发阶段

开发阶段可设置 `enforce: false`，系统仅打印告警但不拦截，方便快速迭代：

```yaml
skills:
  whitelist:
    enforce: false    # 开发模式：告警但不拦截
```

---

## 开发指南

### 添加新工具

1. 在 `src/agent/tools/` 下对应域文件中定义 `@tool` 函数，使用 `ToolResult` 返回：

```python
# src/agent/tools/data.py
from agent.tools.result import ToolResult

@tool
def query_funnel(campaign: str, steps: list[str]) -> str:
    """查询投放漏斗各步骤转化率。"""
    try:
        data = fetch_funnel_data(campaign, steps)
        return ToolResult.ok(format_funnel(data)).serialize()
    except Exception as e:
        return ToolResult.fail(str(e)).serialize()

TOOLS = [..., query_funnel]  # 加入导出列表
```

2. 如需归入特定域，在 `tools/__init__.py` 的 `build_registry()` 中注册到对应 domain。

3. 需要人工审批的工具，在 `config.yaml` 的 `approval.required_tools` 中添加工具名。

### 添加新 Worker

在 `config.yaml` 的 `workers` 中添加：

```yaml
workers:
  notification:
    system_prompt: "你是通知专家。负责管理投放通知和告警。"
    tools: [send_notification, list_notifications]
```

Router 和意图分类器会自动感知新 Worker。如需新增意图类别，在 `core/intent.py` 的 `INTENT_TO_WORKER` 映射中添加。

### 开发新 Skill

在 `skills/` 目录下创建新目录：

```
skills/my_skill/
  skill.yaml              # 清单：name, version, tools, prompt
  tools.py                # @tool 函数定义（使用 ToolResult 返回）
```

注册到白名单并启用：

```bash
# 1. 生成 hash 并注册
python skill_admin.py register skills/my_skill

# 2. 在 config.yaml 中启用
```

```yaml
skills:
  hubs:
    - name: local_dev
      type: local
      path: ./skills
  enabled:
    - my_skill
  whitelist:
    enforce: true
    entries:
      - name: my_skill
        version: "1.0.0"
        hash: "..."       # skill_admin.py register 会自动填入
```

> **注意**：修改 skill 代码后需重新注册（`skill_admin.py register`），否则 hash 校验失败。

### 添加新存储后端

1. 在 `src/agent/memory/` 下创建新文件，实现 `MemoryStore` ABC
2. 在 `memory/__init__.py` 的 `create_store()` 中添加 backend 分支

### 添加新 ContentPart 类型

1. 在 `core/content.py` 的 `ContentPart` 数据类中添加字段
2. 添加对应的 builder 函数
3. 在 `server.py` 的 `ContentPart` Pydantic model 中添加字段
4. 在 `cli.py` 的 `_print_stream_event()` 和 `tui.py` 的 `_display_stream_event()` 中添加渲染逻辑

### 架构约束

- **依赖方向**：`core/` → `tools/` / `context/` / `hooks/` / `skills/` → `rag/` / `memory/` → `llm/` → `config.py`。禁止反向依赖。
- **依赖注入**：Router、Workers、Aggregator 等通过构造参数接收 `ToolRegistry`、`HookManager`、`PromptManager`，不直接 import 全局变量。
- **config.py 集中管理**：所有 Pydantic 配置模型在 `config.py` 中定义，作为叶节点依赖。
- **ToolResult 协议**：所有工具必须返回 `ToolResult.ok()` / `ToolResult.fail()` 序列化结果，Worker 通过 `ToolResult.parse()` 判断成功/失败。
- **ContentPart 协议**：所有面向客户端的输出使用 `core/content.py` 定义的类型，保证 CLI/TUI/API 三端渲染一致。
- **Prompt 外置**：所有 LLM prompt 存放在 `prompts/*.yaml`，代码中保留 fallback 默认值保证向后兼容。
- **Skill 白名单**：生产环境 `whitelist.enforce: true`，未注册或 hash 不匹配的 Skill 不会被加载执行。

---

## 测试

项目使用 pytest 测试框架，测试文件在 `tests/` 目录下。

### 安装测试依赖

```bash
uv sync --extra dev
# 或
.venv/bin/pip install pytest
```

### 运行测试

```bash
# 运行所有测试
.venv/bin/python -m pytest tests/ -v

# 运行特定模块
.venv/bin/python -m pytest tests/test_skill_security.py -v

# 运行特定测试类
.venv/bin/python -m pytest tests/test_hooks.py::TestBuiltinHooks -v
```

### 测试覆盖

| 模块 | 测试文件 | 测试内容 |
|------|---------|---------|
| ToolResult | `test_tool_result.py` | 序列化/反序列化、向后兼容 |
| ContentPart | `test_content.py` | 10 种类型的构建和序列化 |
| Multimodal | `test_multimodal.py` | 多模态消息构建/解析 |
| Config | `test_config.py` | 配置加载、Provider 默认值 |
| ContextManager | `test_context_manager.py` | 滑动窗口、摘要触发、记忆注入 |
| HookManager | `test_hooks.py` | 注册/触发/中断、内置钩子 |
| ToolRegistry | `test_tool_registry.py` | 注册/查询/域分组 |
| MemoryStore | `test_memory_store.py` | 会话 CRUD、长期记忆检索 |
| PromptManager | `test_prompts.py` | 加载/渲染/版本管理 |
| Intent | `test_intent.py` | Mock LLM 意图分类 |
| Router | `test_router.py` | 任务拆解/容错 |
| Worker | `test_workers.py` | ReAct 循环、协商标记解析 |
| Negotiation | `test_negotiation.py` | 协商请求解析、协商节点 |
| Dynamic Workers | `test_dynamic_workers.py` | 动态 Worker 配置和限制 |
| Errors | `test_errors.py` | 超时/执行/Worker 错误类型 |
| Skill Security | `test_skill_security.py` | 白名单校验、hash 计算、篡改检测 |
