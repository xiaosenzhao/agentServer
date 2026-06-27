from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from agent.config import LLMConfig, get_api_key


def resolve_llm(component_config: LLMConfig | None, default_config: LLMConfig) -> BaseChatModel:
    return create_llm(component_config or default_config)


def create_llm(config: LLMConfig) -> BaseChatModel:
    api_key = get_api_key(config)

    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=config.model,
            temperature=config.temperature,
            api_key=api_key,
        )

    from langchain_openai import ChatOpenAI

    kwargs: dict = {
        "model": config.model,
        "temperature": config.temperature,
        "api_key": api_key,
    }
    if config.base_url:
        kwargs["base_url"] = config.base_url

    return ChatOpenAI(**kwargs)
