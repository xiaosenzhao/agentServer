"""Redis storage backend.

Requires: redis>=5.0
Server:   Redis 8.0+ (built-in vector search) or Redis Stack 7.2+ (RediSearch module)
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime

import numpy as np

from agent.memory.base import (
    EMPTY_SESSION,
    MemoryStore,
    deserialize_messages,
    serialize_messages,
)


class RedisStore(MemoryStore):

    def __init__(self, config, embedding_config=None):
        import redis
        from redis.commands.search.field import TagField, TextField, VectorField
        from redis.commands.search.indexDefinition import IndexDefinition, IndexType

        self.r = redis.from_url(config.url, decode_responses=True)
        self.prefix = config.key_prefix
        self.dim = config.embedding_dim
        self._embedding_config = embedding_config
        self._embedder = None

        idx_name = f"{self.prefix}:memory_idx"
        try:
            self.r.ft(idx_name).info()
        except Exception:
            schema = [
                TagField("user_id"),
                TextField("content"),
                VectorField("embedding", "HNSW", {
                    "TYPE": "FLOAT32",
                    "DIM": self.dim,
                    "DISTANCE_METRIC": "COSINE",
                }),
            ]
            self.r.ft(idx_name).create_index(
                schema,
                definition=IndexDefinition(
                    prefix=[f"{self.prefix}:mem:"],
                    index_type=IndexType.HASH,
                ),
            )

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = _create_embedder(self._embedding_config)
        return self._embedder

    def _session_key(self, user_id: str, session_id: str) -> str:
        return f"{self.prefix}:session:{user_id}:{session_id}"

    def _session_pattern(self, user_id: str) -> str:
        return f"{self.prefix}:session:{user_id}:*"

    # ── Session ──

    def save_session(self, user_id: str, session_id: str, messages: list, summary: str, turn_count: int) -> None:
        key = self._session_key(user_id, session_id)
        self.r.hset(key, mapping={
            "messages": serialize_messages(messages),
            "summary": summary,
            "turn_count": str(turn_count),
        })

    def load_session(self, user_id: str, session_id: str) -> dict:
        key = self._session_key(user_id, session_id)
        data = self.r.hgetall(key)
        if not data:
            return dict(EMPTY_SESSION)
        return {
            "messages": deserialize_messages(data["messages"]),
            "summary": data.get("summary", ""),
            "turn_count": int(data.get("turn_count", 0)),
        }

    def list_sessions(self, user_id: str) -> list[dict]:
        pattern = self._session_pattern(user_id)
        prefix_len = len(f"{self.prefix}:session:{user_id}:")
        results = []
        for key in self.r.scan_iter(pattern):
            sid = key[prefix_len:]
            tc = self.r.hget(key, "turn_count")
            results.append({"session_id": sid, "turn_count": int(tc or 0)})
        return sorted(results, key=lambda x: x["session_id"])

    def delete_session(self, user_id: str, session_id: str) -> bool:
        key = self._session_key(user_id, session_id)
        return bool(self.r.delete(key))

    # ── Long-term memory ──

    def save_memory(self, user_id: str, content: str, metadata: dict | None = None) -> str:
        memory_id = str(uuid.uuid4())[:8]
        key = f"{self.prefix}:mem:{memory_id}"
        vec = self.embedder.embed_query(content)
        vec_bytes = np.array(vec, dtype=np.float32).tobytes()

        self.r.hset(key, mapping={
            "user_id": user_id,
            "content": content,
            "metadata": json.dumps(metadata or {}, ensure_ascii=False),
            "created_at": datetime.now().isoformat(),
            "embedding": vec_bytes,
        })
        return memory_id

    def search_memory(self, user_id: str, query: str, top_k: int = 5) -> list[dict]:
        from redis.commands.search.query import Query

        vec = self.embedder.embed_query(query)
        vec_bytes = np.array(vec, dtype=np.float32).tobytes()

        q = (
            Query(f"(@user_id:{{{user_id}}})=>[KNN {top_k} @embedding $vec AS score]")
            .sort_by("score")
            .return_fields("content", "metadata", "score")
            .dialect(2)
        )
        results = self.r.ft(f"{self.prefix}:memory_idx").search(q, {"vec": vec_bytes})

        return [
            {
                "id": doc.id.split(":")[-1],
                "content": doc.content,
                "metadata": json.loads(doc.metadata) if doc.metadata else {},
                "score": float(doc.score),
            }
            for doc in results.docs
        ]

    def load_all_memories(self, user_id: str) -> list[dict]:
        from redis.commands.search.query import Query

        q = Query(f"@user_id:{{{user_id}}}").return_fields("content", "metadata")
        results = self.r.ft(f"{self.prefix}:memory_idx").search(q)
        return [
            {
                "id": doc.id.split(":")[-1],
                "content": doc.content,
                "metadata": json.loads(doc.metadata) if doc.metadata else {},
            }
            for doc in results.docs
        ]


def _create_embedder(config):
    if config is None or config.provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=config.model if config else "text-embedding-3-small")

    if config.provider == "dashscope":
        from langchain_community.embeddings import DashScopeEmbeddings
        return DashScopeEmbeddings(model=config.model)

    raise ValueError(f"Unknown embedding provider: {config.provider}")
