"""Chroma storage backend.

Requires: chromadb>=1.0
Modes:    persistent (local files) or client (remote Chroma server)
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime

from agent.memory.base import (
    EMPTY_SESSION,
    MemoryStore,
    deserialize_messages,
    serialize_messages,
)


class ChromaStore(MemoryStore):

    def __init__(self, config, embedding_config=None):
        import chromadb

        if config.mode == "client":
            self.client = chromadb.HttpClient(host=config.host, port=config.port)
        else:
            self.client = chromadb.PersistentClient(path=config.path)

        self.sessions = self.client.get_or_create_collection(
            name="sessions",
            metadata={"hnsw:space": "cosine"},
        )
        self.memories = self.client.get_or_create_collection(
            name="memories",
            metadata={"hnsw:space": "cosine"},
        )

    def _doc_id(self, user_id: str, session_id: str) -> str:
        return f"{user_id}:{session_id}"

    # ── Session ──

    def save_session(self, user_id: str, session_id: str, messages: list, summary: str, turn_count: int) -> None:
        doc_id = self._doc_id(user_id, session_id)
        self.sessions.upsert(
            ids=[doc_id],
            documents=[summary or "(no summary)"],
            metadatas=[{
                "user_id": user_id,
                "session_id": session_id,
                "messages": serialize_messages(messages),
                "summary": summary,
                "turn_count": turn_count,
            }],
        )

    def load_session(self, user_id: str, session_id: str) -> dict:
        doc_id = self._doc_id(user_id, session_id)
        try:
            result = self.sessions.get(ids=[doc_id], include=["metadatas"])
            if not result["ids"]:
                return dict(EMPTY_SESSION)
            meta = result["metadatas"][0]
            if meta.get("user_id") != user_id:
                return dict(EMPTY_SESSION)
            return {
                "messages": deserialize_messages(meta["messages"]),
                "summary": meta.get("summary", ""),
                "turn_count": int(meta.get("turn_count", 0)),
            }
        except Exception:
            return dict(EMPTY_SESSION)

    def list_sessions(self, user_id: str) -> list[dict]:
        results = self.sessions.get(
            where={"user_id": user_id},
            include=["metadatas"],
        )
        items = []
        for meta in results.get("metadatas", []):
            items.append({
                "session_id": meta.get("session_id", ""),
                "turn_count": int(meta.get("turn_count", 0)),
            })
        return sorted(items, key=lambda x: x["session_id"])

    def delete_session(self, user_id: str, session_id: str) -> bool:
        doc_id = self._doc_id(user_id, session_id)
        try:
            self.sessions.delete(ids=[doc_id])
            return True
        except Exception:
            return False

    # ── Long-term memory ──

    def save_memory(self, user_id: str, content: str, metadata: dict | None = None) -> str:
        memory_id = str(uuid.uuid4())[:8]
        meta = metadata or {}
        meta["user_id"] = user_id
        meta["created_at"] = datetime.now().isoformat()
        self.memories.add(
            ids=[memory_id],
            documents=[content],
            metadatas=[meta],
        )
        return memory_id

    def search_memory(self, user_id: str, query: str, top_k: int = 5) -> list[dict]:
        results = self.memories.query(
            query_texts=[query],
            n_results=top_k,
            where={"user_id": user_id},
            include=["documents", "metadatas", "distances"],
        )
        items = []
        if results["ids"] and results["ids"][0]:
            for i, mid in enumerate(results["ids"][0]):
                items.append({
                    "id": mid,
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": results["distances"][0][i] if results["distances"] else None,
                })
        return items

    def load_all_memories(self, user_id: str) -> list[dict]:
        results = self.memories.get(
            where={"user_id": user_id},
            include=["documents", "metadatas"],
        )
        items = []
        for i, mid in enumerate(results["ids"]):
            items.append({
                "id": mid,
                "content": results["documents"][i],
                "metadata": results["metadatas"][i] if results["metadatas"] else {},
            })
        return items
