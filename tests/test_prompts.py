from agent.core.prompts import PromptManager


class TestPromptManager:

    def test_load_and_get(self, prompt_manager):
        result = prompt_manager.get("test_prompt")
        assert result == "Hello {{name}}"

    def test_get_missing_with_fallback(self, prompt_manager):
        result = prompt_manager.get("nonexistent", "default text")
        assert result == "default text"

    def test_get_missing_no_fallback(self, prompt_manager):
        result = prompt_manager.get("nonexistent")
        assert result == ""

    def test_render(self, prompt_manager):
        result = prompt_manager.render("test_prompt", name="World")
        assert result == "Hello World"

    def test_render_missing_with_fallback(self, prompt_manager):
        result = prompt_manager.render("missing", fallback="Hi {{name}}", name="Bob")
        assert result == "Hi Bob"

    def test_version(self, prompt_manager):
        assert prompt_manager.version("test_prompt") == "1.0"
        assert prompt_manager.version("nonexistent") == "0.0"

    def test_list_prompts(self, prompt_manager):
        listing = prompt_manager.list_prompts()
        assert "test_prompt" in listing
        assert listing["test_prompt"] == "1.0"

    def test_has(self, prompt_manager):
        assert prompt_manager.has("test_prompt") is True
        assert prompt_manager.has("nonexistent") is False

    def test_nonexistent_dir(self, tmp_path):
        pm = PromptManager(tmp_path / "nope")
        assert pm.get("anything") == ""
        assert pm.list_prompts() == {}


class TestPromptManagerWithRealPrompts:

    def test_loads_project_prompts(self):
        pm = PromptManager("prompts")
        if pm.has("intent_classifier"):
            prompt = pm.get("intent_classifier")
            assert "意图分类器" in prompt
            assert pm.version("intent_classifier") == "1.0"

    def test_all_prompts_have_versions(self):
        pm = PromptManager("prompts")
        for key, version in pm.list_prompts().items():
            assert version != "0.0", f"Prompt '{key}' missing version"
