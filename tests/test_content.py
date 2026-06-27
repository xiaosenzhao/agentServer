from agent.core.content import (
    text, image, code, table, thinking, tool_use,
    error, choices, confirm, progress, citation,
)


class TestContentPart:

    def test_text(self):
        p = text("hello")
        d = p.to_dict()
        assert d == {"type": "text", "text": "hello"}

    def test_image(self):
        p = image("https://example.com/img.png")
        d = p.to_dict()
        assert d == {"type": "image_url", "url": "https://example.com/img.png"}

    def test_code(self):
        p = code("print(1)", "python")
        d = p.to_dict()
        assert d["type"] == "code"
        assert d["code"] == "print(1)"
        assert d["language"] == "python"

    def test_table(self):
        p = table(["A", "B"], [["1", "2"], ["3", "4"]], "test table")
        d = p.to_dict()
        assert d["type"] == "table"
        assert d["headers"] == ["A", "B"]
        assert len(d["rows"]) == 2
        assert d["caption"] == "test table"

    def test_thinking(self):
        p = thinking("reasoning step")
        d = p.to_dict()
        assert d == {"type": "thinking", "text": "reasoning step"}

    def test_tool_use(self):
        p = tool_use("search", {"q": "test"}, result="found", success=True)
        d = p.to_dict()
        assert d["type"] == "tool_use"
        assert d["tool"] == "search"
        assert d["args"] == {"q": "test"}
        assert d["result"] == "found"
        assert d["success"] is True

    def test_error(self):
        p = error("oops")
        d = p.to_dict()
        assert d == {"type": "error", "text": "oops"}

    def test_choices(self):
        p = choices("Pick one", ["A", "B", "C"])
        d = p.to_dict()
        assert d["type"] == "choices"
        assert d["question"] == "Pick one"
        assert d["options"] == ["A", "B", "C"]

    def test_choices_multi_select(self):
        p = choices("Pick", ["A", "B"], multi_select=True)
        d = p.to_dict()
        assert d["multi_select"] is True

    def test_confirm(self):
        p = confirm("Sure?", confirm_label="Yes", reject_label="No")
        d = p.to_dict()
        assert d["type"] == "confirm"
        assert d["confirm_label"] == "Yes"
        assert d["reject_label"] == "No"

    def test_progress(self):
        p = progress("Loading", current=3, total=10)
        d = p.to_dict()
        assert d["type"] == "progress"
        assert d["current"] == 3
        assert d["total"] == 10

    def test_citation(self):
        p = citation("doc.pdf", "some text")
        d = p.to_dict()
        assert d["type"] == "citation"
        assert d["source"] == "doc.pdf"
        assert d["content"] == "some text"

    def test_false_booleans_excluded(self):
        p = choices("Q", ["A"], multi_select=False, allow_custom=False)
        d = p.to_dict()
        assert "multi_select" not in d
        assert "allow_custom" not in d
