from agent.tools.registry import ToolRegistry
from tests.conftest import mock_tool_a, mock_tool_b


class TestToolRegistry:

    def test_register_and_get(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        assert reg.get("mock_tool_a") is mock_tool_a
        assert reg.get("nonexistent") is None

    def test_register_many(self):
        reg = ToolRegistry()
        reg.register_many([mock_tool_a, mock_tool_b], domain="test")
        assert len(reg) == 2

    def test_get_by_names(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        reg.register(mock_tool_b)
        tools = reg.get_by_names(["mock_tool_a", "nonexistent"])
        assert len(tools) == 1
        assert tools[0].name == "mock_tool_a"

    def test_domain_grouping(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a, domain="d1")
        reg.register(mock_tool_b, domain="d2")
        d1_tools = reg.get_domain_tools("d1")
        assert len(d1_tools) == 1
        assert d1_tools[0].name == "mock_tool_a"

    def test_all_tools(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        reg.register(mock_tool_b)
        assert len(reg.all_tools()) == 2
        assert set(reg.all_names()) == {"mock_tool_a", "mock_tool_b"}

    def test_descriptions(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        desc = reg.descriptions()
        assert "mock_tool_a" in desc

    def test_contains(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a)
        assert "mock_tool_a" in reg
        assert "nonexistent" not in reg

    def test_domain_names(self):
        reg = ToolRegistry()
        reg.register(mock_tool_a, domain="test")
        names = reg.get_domain_names("test")
        assert names == ["mock_tool_a"]
        assert reg.get_domain_names("empty") == []
