from __future__ import annotations

import asyncio

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from agent.config import MCPServerConfig


def _build_connections(servers: dict[str, MCPServerConfig]) -> dict:
    connections = {}
    for name, cfg in servers.items():
        if cfg.transport == "stdio":
            conn: dict = {
                "transport": "stdio",
                "command": cfg.command,
                "args": cfg.args,
            }
            if cfg.env:
                conn["env"] = cfg.env
        elif cfg.transport in ("http", "streamable_http"):
            conn = {
                "transport": "streamable_http",
                "url": cfg.url,
            }
        elif cfg.transport == "sse":
            conn = {
                "transport": "sse",
                "url": cfg.url,
            }
        else:
            raise ValueError(f"Unsupported MCP transport: {cfg.transport}")
        connections[name] = conn
    return connections


async def _load_mcp_tools(servers: dict[str, MCPServerConfig]) -> list[BaseTool]:
    if not servers:
        return []
    connections = _build_connections(servers)
    client = MultiServerMCPClient(connections)
    return await client.get_tools()


def load_mcp_tools(servers: dict[str, MCPServerConfig]) -> list[BaseTool]:
    if not servers:
        return []
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(lambda: asyncio.run(_load_mcp_tools(servers))).result()
    else:
        return asyncio.run(_load_mcp_tools(servers))
