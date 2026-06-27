from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}


def load_image(source: str) -> dict:
    """Load an image from file path, URL, or raw base64. Returns image_url dict."""
    if source.startswith("data:image/"):
        return {"type": "image_url", "image_url": {"url": source}}

    if source.startswith(("http://", "https://")):
        resp = httpx.get(source, timeout=30, follow_redirects=True)
        resp.raise_for_status()
        mime = resp.headers.get("content-type", "image/png").split(";")[0]
        b64 = base64.b64encode(resp.content).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    path = Path(source)
    if path.is_file():
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    raise ValueError(f"Cannot load image: {source}")


def build_multimodal_message(text: str, images: list[str] | None = None) -> HumanMessage:
    """Build a HumanMessage with text and optional images.

    images: list of file paths, URLs, or data URIs.
    """
    if not images:
        return HumanMessage(content=text)

    content: list[dict] = [{"type": "text", "text": text}]
    for img_source in images:
        content.append(load_image(img_source))
    return HumanMessage(content=content)


def extract_text(message) -> str:
    """Extract text from a potentially multimodal message."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(parts)
    return str(content)


def extract_images(message) -> list[dict]:
    """Extract image_url dicts from a multimodal message."""
    content = message.content
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]


def format_ai_content(message) -> list[dict]:
    """Convert an AIMessage's content into a list of typed content parts for the API response.

    Handles plain string content, list-of-dicts multimodal content,
    and rich ContentPart objects stored on the message.
    """
    from agent.core.content import ContentPart as CP

    rich_parts = getattr(message, "additional_kwargs", {}).get("content_parts", None)
    if rich_parts:
        return [p.to_dict() if isinstance(p, CP) else p for p in rich_parts]

    content = message.content
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, CP):
                parts.append(p.to_dict())
            elif isinstance(p, dict):
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image_url":
                    parts.append({"type": "image_url", "url": p["image_url"]["url"]})
                else:
                    parts.append(p)
            elif isinstance(p, str):
                parts.append({"type": "text", "text": p})
        return parts
    return [{"type": "text", "text": str(content)}]


def is_image_path(text: str) -> bool:
    """Check if text looks like an image file path."""
    try:
        return Path(text).suffix.lower() in _IMAGE_EXTENSIONS
    except (OSError, ValueError):
        return False
