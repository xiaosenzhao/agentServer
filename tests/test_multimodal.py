from langchain_core.messages import AIMessage, HumanMessage

from agent.core.multimodal import (
    build_multimodal_message,
    extract_images,
    extract_text,
    format_ai_content,
    is_image_path,
)


class TestBuildMultimodalMessage:

    def test_text_only(self):
        msg = build_multimodal_message("hello")
        assert isinstance(msg, HumanMessage)
        assert msg.content == "hello"

    def test_with_no_images_explicit_none(self):
        msg = build_multimodal_message("hello", None)
        assert msg.content == "hello"

    def test_with_empty_images(self):
        msg = build_multimodal_message("hello", [])
        assert msg.content == "hello"


class TestExtractText:

    def test_string_content(self):
        msg = HumanMessage(content="plain text")
        assert extract_text(msg) == "plain text"

    def test_list_content(self):
        msg = HumanMessage(content=[
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            {"type": "text", "text": "world"},
        ])
        assert extract_text(msg) == "hello\nworld"


class TestExtractImages:

    def test_no_images(self):
        msg = HumanMessage(content="text only")
        assert extract_images(msg) == []

    def test_with_images(self):
        msg = HumanMessage(content=[
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ])
        imgs = extract_images(msg)
        assert len(imgs) == 1
        assert imgs[0]["type"] == "image_url"


class TestFormatAiContent:

    def test_string_content(self):
        msg = AIMessage(content="hello")
        parts = format_ai_content(msg)
        assert parts == [{"type": "text", "text": "hello"}]

    def test_empty_content(self):
        msg = AIMessage(content="")
        parts = format_ai_content(msg)
        assert parts == []


class TestIsImagePath:

    def test_png(self):
        assert is_image_path("photo.png") is True

    def test_jpg(self):
        assert is_image_path("/path/to/img.jpg") is True

    def test_txt(self):
        assert is_image_path("file.txt") is False

    def test_no_extension(self):
        assert is_image_path("README") is False
