from agent.tools.result import ToolResult


class TestToolResult:

    def test_ok_serialize_roundtrip(self):
        tr = ToolResult.ok("hello world")
        serialized = tr.serialize()
        assert serialized.startswith("##TOOL_RESULT##")
        parsed = ToolResult.parse(serialized)
        assert parsed.success is True
        assert parsed.data == "hello world"
        assert parsed.content == "hello world"

    def test_fail_serialize_roundtrip(self):
        tr = ToolResult.fail("something broke")
        serialized = tr.serialize()
        parsed = ToolResult.parse(serialized)
        assert parsed.success is False
        assert parsed.error == "something broke"
        assert parsed.content == "something broke"

    def test_ok_with_metadata(self):
        tr = ToolResult.ok("data", sql="SELECT 1", source="db")
        serialized = tr.serialize()
        parsed = ToolResult.parse(serialized)
        assert parsed.success is True
        assert parsed.metadata["sql"] == "SELECT 1"
        assert parsed.metadata["source"] == "db"

    def test_parse_raw_string_backward_compat(self):
        parsed = ToolResult.parse("plain text result")
        assert parsed.success is True
        assert parsed.data == "plain text result"

    def test_parse_invalid_json_after_marker(self):
        parsed = ToolResult.parse("##TOOL_RESULT##not-json")
        assert parsed.success is True
        assert parsed.data == "##TOOL_RESULT##not-json"

    def test_content_property(self):
        assert ToolResult.ok("d").content == "d"
        assert ToolResult.fail("e").content == "e"

    def test_empty_ok(self):
        tr = ToolResult.ok("")
        assert tr.success is True
        assert tr.data == ""
