from __future__ import annotations

import asyncio
import uuid

import httpx
from langchain_core.tools import BaseTool, StructuredTool

from agent.config import SubAgentConfig
from agent.tools.result import ToolResult


def _create_agent_as_tool(name: str, cfg: SubAgentConfig) -> BaseTool:
    endpoint = cfg.endpoint

    def call_agent(query: str) -> str:
        try:
            with httpx.Client(timeout=60) as client:
                resp = client.post(endpoint, json={"message": query})
                resp.raise_for_status()
                data = resp.json()
                reply = data.get("reply", data.get("content", str(data)))
                return ToolResult.ok(reply).serialize()
        except httpx.HTTPStatusError as e:
            return ToolResult.fail(f"HTTP {e.response.status_code}: {e.response.text[:200]}").serialize()
        except httpx.RequestError as e:
            return ToolResult.fail(f"请求失败: {type(e).__name__}: {e}").serialize()

    return StructuredTool.from_function(
        func=call_agent,
        name=f"agent_{name}",
        description=cfg.description or f"调用外部Agent: {name}",
    )


def _create_a2a_tool(name: str, cfg: SubAgentConfig) -> BaseTool:
    url = cfg.url

    async def _call_a2a(query: str) -> str:
        from a2a.client.client_factory import ClientFactory
        from a2a.types.a2a_pb2 import Message, Part, SendMessageRequest

        factory = ClientFactory()
        async with await factory.create_from_url(url) as client:
            message = Message(
                role="user",
                message_id=str(uuid.uuid4()),
                parts=[Part(text=query)],
            )
            request = SendMessageRequest(message=message)

            result_text = ""
            async for response in client.send_message(request):
                task = response.result
                if task and task.artifacts:
                    for artifact in task.artifacts:
                        for part in artifact.parts:
                            if part.text:
                                result_text += part.text

            if result_text:
                return ToolResult.ok(result_text).serialize()
            return ToolResult.fail("Agent returned no response").serialize()

    def call_a2a_sync(query: str) -> str:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(lambda: asyncio.run(_call_a2a(query))).result()
        else:
            return asyncio.run(_call_a2a(query))

    return StructuredTool.from_function(
        func=call_a2a_sync,
        name=f"agent_{name}",
        description=cfg.description or f"通过A2A协议调用外部Agent: {name}",
    )


def load_sub_agent_tools(sub_agents: dict[str, SubAgentConfig]) -> list[BaseTool]:
    if not sub_agents:
        return []

    tools: list[BaseTool] = []
    for name, cfg in sub_agents.items():
        if cfg.mode == "agent_as_tool":
            tools.append(_create_agent_as_tool(name, cfg))
        elif cfg.mode == "a2a":
            tools.append(_create_a2a_tool(name, cfg))
        else:
            raise ValueError(f"Unknown sub-agent mode: {cfg.mode}")

    return tools
