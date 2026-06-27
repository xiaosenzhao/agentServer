from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class MCPServerConfig(BaseModel):
    transport: str = "stdio"
    command: Optional[str] = None
    args: list[str] = []
    url: Optional[str] = None
    env: Optional[dict[str, str]] = None


class ContextConfig(BaseModel):
    window_size: int = 10
    max_summary_tokens: int = 500
    memory_top_k: int = 3


class SubAgentConfig(BaseModel):
    mode: str = "agent_as_tool"
    description: str = ""
    endpoint: Optional[str] = None
    url: Optional[str] = None


class ApprovalConfig(BaseModel):
    enabled: bool = True
    required_tools: list[str] = []


class HooksConfig(BaseModel):
    enabled: bool = True
    on_input: list[str] = []
    before_tool_call: list[str] = []
    after_tool_call: list[str] = []
    rate_limit_max_calls: int = 10
    rate_limit_window: int = 60


class AgentConfig(BaseModel):
    system_prompt: str = ""
    max_iterations: int = 10


# ── Router & Worker configs ──

class RouterConfig(BaseModel):
    llm: Optional[LLMConfig] = None


class WorkerConfig(BaseModel):
    system_prompt: str = ""
    tools: list[str] = []
    llm: Optional[LLMConfig] = None


# ── Storage configs ──

class LocalFileConfig(BaseModel):
    data_dir: str = "data/storage"


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379"
    key_prefix: str = "agent"
    embedding_dim: int = 1536


class OpenSearchConfig(BaseModel):
    hosts: list[str] = ["https://localhost:9200"]
    http_auth: Optional[list[str]] = None
    verify_certs: bool = True
    index_prefix: str = "agent"
    embedding_dim: int = 1536


class ChromaConfig(BaseModel):
    mode: str = "persistent"
    path: str = "data/chroma"
    host: str = "localhost"
    port: int = 8100


class StorageConfig(BaseModel):
    backend: str = "local_file"
    local_file: LocalFileConfig = LocalFileConfig()
    redis: RedisConfig = RedisConfig()
    opensearch: OpenSearchConfig = OpenSearchConfig()
    chroma: ChromaConfig = ChromaConfig()


class EmbeddingConfig(BaseModel):
    provider: str = "openai"
    model: str = "text-embedding-3-small"


# ── Scheduler configs ──

class SchedulerConfig(BaseModel):
    backend: str = "redis"
    enabled: bool = False
    redis_url: str = "redis://localhost:6379"
    prefix: str = "agent"
    heartbeat_interval: int = 10
    heartbeat_ttl: int = 30
    lock_ttl: int = 120
    poll_interval: int = 10
    # SchedulerX fields
    access_key_id: str = ""
    access_key_secret: str = ""
    endpoint: str = "schedulerx.aliyuncs.com"
    namespace: str = ""
    group_id: str = ""
    callback_url: str = "http://localhost:8000/chat"


# ── RAG configs ──

class CollectionConfig(BaseModel):
    description: str = ""
    source_dir: str = ""


class DocumentStoreConfig(BaseModel):
    vectorstore_config: Optional[dict] = None
    chunk_size: int = 1000
    chunk_overlap: int = 200
    collections: dict[str, CollectionConfig] = {}


class DatabaseConfig(BaseModel):
    uri: str = "sqlite:///data/outbound.db"
    include_tables: list[str] = []


class RAGConfig(BaseModel):
    document_store: DocumentStoreConfig = DocumentStoreConfig()
    database: DatabaseConfig = DatabaseConfig()


class CheckpointerConfig(BaseModel):
    type: str = "file"
    path: str = "data/checkpoints"


class PromptsConfig(BaseModel):
    dir: str = "prompts"


class TimeoutConfig(BaseModel):
    graph_timeout: int = 300
    node_timeout: int = 120
    worker_timeout: int = 60


class DynamicWorkerConfig(BaseModel):
    enabled: bool = True
    max_dynamic_workers: int = 3
    max_total_workers: int = 8
    allowed_tools: list[str] = []
    default_max_iterations: int = 5


# ── Top-level config ──

class AppConfig(BaseModel):
    llm: LLMConfig = LLMConfig()
    agent: AgentConfig = AgentConfig()
    approval: ApprovalConfig = ApprovalConfig()
    hooks: HooksConfig = HooksConfig()
    router: RouterConfig = RouterConfig()
    workers: dict[str, WorkerConfig] = {}
    context: ContextConfig = ContextConfig()
    storage: StorageConfig = StorageConfig()
    checkpointer: CheckpointerConfig = CheckpointerConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    rag: RAGConfig = RAGConfig()
    prompts: PromptsConfig = PromptsConfig()
    timeout: TimeoutConfig = TimeoutConfig()
    dynamic_workers: DynamicWorkerConfig = DynamicWorkerConfig()
    skills: dict = {}
    mcp_servers: dict[str, MCPServerConfig] = {}
    sub_agents: dict[str, SubAgentConfig] = {}
    server: ServerConfig = ServerConfig()


_PROVIDER_DEFAULTS: dict[str, dict] = {
    "openai": {"api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"api_key_env": "ANTHROPIC_API_KEY"},
    "deepseek": {
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
    },
    "qwen": {
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
}


def _apply_provider_defaults(llm_config: LLMConfig) -> None:
    defaults = _PROVIDER_DEFAULTS.get(llm_config.provider, {})
    if llm_config.api_key_env is None:
        llm_config.api_key_env = defaults.get("api_key_env")
    if llm_config.base_url is None:
        llm_config.base_url = defaults.get("base_url")


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    path = Path(path)
    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    else:
        raw = {}

    config = AppConfig(**raw)

    _apply_provider_defaults(config.llm)
    if config.router.llm:
        _apply_provider_defaults(config.router.llm)
    for worker in config.workers.values():
        if worker.llm:
            _apply_provider_defaults(worker.llm)

    return config


def get_api_key(config: LLMConfig) -> str:
    env_var = config.api_key_env or "OPENAI_API_KEY"
    key = os.environ.get(env_var, "")
    if not key:
        raise ValueError(f"Environment variable {env_var} is not set")
    return key
