from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from agent.memory.base import (
    EMPTY_SESSION,
    MemoryStore,
    deserialize_messages,
    serialize_messages,
)


class LocalFileStore(MemoryStore):

    def __init__(self, config):
        self.data_dir = Path(config.data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.memory_dir = self.data_dir / "memory"

    def _user_session_dir(self, user_id: str) -> Path:
        d = self.sessions_dir / user_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ── Session ──

    def save_session(self, user_id: str, session_id: str, messages: list, summary: str, turn_count: int) -> None:
        path = self._user_session_dir(user_id) / f"{session_id}.json"
        data = {
            "messages": serialize_messages(messages),
            "summary": summary,
            "turn_count": turn_count,
        }
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_session(self, user_id: str, session_id: str) -> dict:
        path = self._user_session_dir(user_id) / f"{session_id}.json"
        if not path.exists():
            return dict(EMPTY_SESSION)
        with open(path) as f:
            data = json.load(f)
        return {
            "messages": deserialize_messages(data["messages"]),
            "summary": data.get("summary", ""),
            "turn_count": data.get("turn_count", 0),
        }

    def list_sessions(self, user_id: str) -> list[dict]:
        d = self.sessions_dir / user_id
        if not d.exists():
            return []
        results = []
        for f in sorted(d.glob("*.json")):
            try:
                with open(f) as fp:
                    data = json.load(fp)
                results.append({
                    "session_id": f.stem,
                    "turn_count": data.get("turn_count", 0),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return results

    def delete_session(self, user_id: str, session_id: str) -> bool:
        path = self._user_session_dir(user_id) / f"{session_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    # ── Long-term memory ──

    def save_memory(self, user_id: str, content: str, metadata: dict | None = None) -> str:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        path = self.memory_dir / f"{user_id}.json"
        memories = self._load_raw(path)
        memory_id = str(uuid.uuid4())[:8]
        memories.append({
            "id": memory_id,
            "content": content,
            "metadata": metadata or {},
            "created_at": datetime.now().isoformat(),
        })
        with open(path, "w") as f:
            json.dump(memories, f, ensure_ascii=False, indent=2)
        return memory_id

    def search_memory(self, user_id: str, query: str, top_k: int = 5) -> list[dict]:
        path = self.memory_dir / f"{user_id}.json"
        memories = self._load_raw(path)
        results = [m for m in memories if query in m["content"]]
        if not results:
            results = memories
        return results[:top_k]

    def load_all_memories(self, user_id: str) -> list[dict]:
        path = self.memory_dir / f"{user_id}.json"
        return self._load_raw(path)

    @staticmethod
    def _load_raw(path: Path) -> list:
        if not path.exists():
            return []
        with open(path) as f:
            return json.load(f)
