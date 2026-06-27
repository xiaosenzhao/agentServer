import os
from pathlib import Path

from agent.config import (
    AppConfig, LLMConfig, DynamicWorkerConfig, PromptsConfig,
    TimeoutConfig, WorkerConfig, load_config, _apply_provider_defaults,
    get_api_key,
)


class TestLLMConfig:

    def test_defaults(self):
        c = LLMConfig()
        assert c.provider == "openai"
        assert c.model == "gpt-4o-mini"
        assert c.temperature == 0.7


class TestProviderDefaults:

    def test_openai_defaults(self):
        c = LLMConfig(provider="openai")
        _apply_provider_defaults(c)
        assert c.api_key_env == "OPENAI_API_KEY"
        assert c.base_url is None

    def test_deepseek_defaults(self):
        c = LLMConfig(provider="deepseek")
        _apply_provider_defaults(c)
        assert c.api_key_env == "DEEPSEEK_API_KEY"
        assert "deepseek" in c.base_url

    def test_qwen_defaults(self):
        c = LLMConfig(provider="qwen")
        _apply_provider_defaults(c)
        assert c.api_key_env == "DASHSCOPE_API_KEY"
        assert "dashscope" in c.base_url

    def test_explicit_override(self):
        c = LLMConfig(provider="openai", api_key_env="MY_KEY", base_url="http://local")
        _apply_provider_defaults(c)
        assert c.api_key_env == "MY_KEY"
        assert c.base_url == "http://local"


class TestAppConfig:

    def test_new_configs_have_defaults(self):
        c = AppConfig()
        assert isinstance(c.prompts, PromptsConfig)
        assert c.prompts.dir == "prompts"
        assert isinstance(c.timeout, TimeoutConfig)
        assert c.timeout.graph_timeout == 300
        assert isinstance(c.dynamic_workers, DynamicWorkerConfig)
        assert c.dynamic_workers.max_dynamic_workers == 3

    def test_timeout_config(self):
        c = TimeoutConfig(graph_timeout=60, node_timeout=30, worker_timeout=15)
        assert c.graph_timeout == 60

    def test_dynamic_worker_config(self):
        c = DynamicWorkerConfig(enabled=False, max_dynamic_workers=1)
        assert c.enabled is False
        assert c.max_dynamic_workers == 1


class TestLoadConfig:

    def test_load_missing_file(self, tmp_path):
        c = load_config(tmp_path / "nonexistent.yaml")
        assert isinstance(c, AppConfig)
        assert c.llm.provider == "openai"

    def test_load_from_yaml(self, tmp_path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("llm:\n  provider: anthropic\n  model: claude-3\n")
        c = load_config(cfg_file)
        assert c.llm.provider == "anthropic"
        assert c.llm.model == "claude-3"


class TestGetApiKey:

    def test_raises_on_missing_env(self):
        c = LLMConfig(api_key_env="NONEXISTENT_KEY_12345")
        try:
            get_api_key(c)
            assert False, "Should have raised"
        except ValueError as e:
            assert "NONEXISTENT_KEY_12345" in str(e)

    def test_reads_env(self, monkeypatch):
        monkeypatch.setenv("TEST_API_KEY_XYZ", "sk-test123")
        c = LLMConfig(api_key_env="TEST_API_KEY_XYZ")
        assert get_api_key(c) == "sk-test123"
