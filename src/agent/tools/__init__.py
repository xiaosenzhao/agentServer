from agent.tools.registry import ToolRegistry
from agent.tools.general import TOOLS as _general_tools
from agent.tools.data import TOOLS as _data_tools
from agent.tools.strategy import TOOLS as _strategy_tools
from agent.tools.content import TOOLS as _content_tools
from agent.tools.rag_tools import TOOLS as _rag_tools, init_rag_tools
from agent.tools.scheduler_tools import TOOLS as _scheduler_tools, init_scheduler_tools, get_scheduler

_DOMAIN_MAPPING = {
    "general": _general_tools + _scheduler_tools,
    "data": _data_tools,
    "strategy": _strategy_tools,
    "content": _content_tools,
}

_RAG_DOMAINS = {"general": ["search_docs"], "strategy": ["search_docs", "query_database"], "data": ["query_database"]}


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register_many(_general_tools, domain="general")
    registry.register_many(_data_tools, domain="data")
    registry.register_many(_strategy_tools, domain="strategy")
    registry.register_many(_content_tools, domain="content")

    for tool in _rag_tools:
        for domain, names in _RAG_DOMAINS.items():
            if tool.name in names:
                registry.register(tool, domain=domain)

    registry.register_many(_scheduler_tools, domain="general")

    return registry


__all__ = [
    "ToolRegistry",
    "build_registry",
    "init_rag_tools",
    "init_scheduler_tools",
    "get_scheduler",
]
