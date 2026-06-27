"""OpenSearch storage backend.

Requires: opensearch-py>=2.0
Server:   Alibaba Cloud OpenSearch or self-hosted OpenSearch 2.x+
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


class OpenSearchStore(MemoryStore):

    def __init__(self, config, embedding_config=None):
        from opensearchpy import OpenSearch

        self.client = OpenSearch(
            hosts=config.hosts,
            http_auth=tuple(config.http_auth) if config.http_auth else None,
            use_ssl=any("https" in h for h in config.hosts),
            verify_certs=config.verify_certs,
        )
        self.session_index = f"{config.index_prefix}_sessions"
        self.memory_index = f"{config.index_prefix}_memories"
        self.dim = config.embedding_dim
        self._embedding_config = embedding_config
        self._embedder = None

        self._ensure_indices()

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = _create_embedder(self._embedding_config)
        return self._embedder

    def _doc_id(self, user_id: str, session_id: str) -> str:
        return f"{user_id}:{session_id}"

    def _ensure_indices(self):
        if not self.client.indices.exists(self.session_index):
            self.client.indices.create(self.session_index, body={
                "mappings": {
                    "properties": {
                        "user_id": {"type": "keyword"},
                        "session_id": {"type": "keyword"},
                        "messages": {"type": "text", "index": False},
                        "summary": {"type": "text", "index": False},
                        "turn_count": {"type": "integer"},
                    }
                }
            })

        if not self.client.indices.exists(self.memory_index):
            self.client.indices.create(self.memory_index, body={
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "user_id": {"type": "keyword"},
                        "content": {"type": "text"},
                        "metadata": {"type": "text", "index": False},
                        "created_at": {"type": "date"},
                        "embedding": {
                            "type": "knn_vector",
                            "dimension": self.dim,
                            "method": {
                                "name": "hnsw",
                                "space_type": "cosinesimil",
                                "engine": "lucene",
                            },
                        },
                    }
                }
            })

    # ── Session ──

    def save_session(self, user_id: str, session_id: str, messages: list, summary: str, turn_count: int) -> None:
        self.client.index(
            index=self.session_index,
            id=self._doc_id(user_id, session_id),
            body={
                "user_id": user_id,
                "session_id": session_id,
                "messages": serialize_messages(messages),
                "summary": summary,
                "turn_count": turn_count,
            },
            refresh=True,
        )

    def load_session(self, user_id: str, session_id: str) -> dict:
        try:
            doc = self.client.get(index=self.session_index, id=self._doc_id(user_id, session_id))
            src = doc["_source"]
            if src.get("user_id") != user_id:
                return dict(EMPTY_SESSION)
            return {
                "messages": deserialize_messages(src["messages"]),
                "summary": src.get("summary", ""),
                "turn_count": src.get("turn_count", 0),
            }
        except Exception:
            return dict(EMPTY_SESSION)

    def list_sessions(self, user_id: str) -> list[dict]:
        body = {
            "size": 100,
            "query": {"term": {"user_id": user_id}},
            "_source": ["session_id", "turn_count"],
            "sort": [{"session_id": "asc"}],
        }
        resp = self.client.search(index=self.session_index, body=body)
        return [
            {
                "session_id": hit["_source"]["session_id"],
                "turn_count": hit["_source"].get("turn_count", 0),
            }
            for hit in resp["hits"]["hits"]
        ]

    def delete_session(self, user_id: str, session_id: str) -> bool:
        try:
            self.client.delete(index=self.session_index, id=self._doc_id(user_id, session_id), refresh=True)
            return True
        except Exception:
            return False

    # ── Long-term memory ──

    def save_memory(self, user_id: str, content: str, metadata: dict | None = None) -> str:
        memory_id = str(uuid.uuid4())[:8]
        vec = self.embedder.embed_query(content)
        self.client.index(
            index=self.memory_index,
            id=memory_id,
            body={
                "user_id": user_id,
                "content": content,
                "metadata": json.dumps(metadata or {}, ensure_ascii=False),
                "created_at": datetime.now().isoformat(),
                "embedding": vec,
            },
            refresh=True,
        )
        return memory_id

    def search_memory(self, user_id: str, query: str, top_k: int = 5) -> list[dict]:
        vec = self.embedder.embed_query(query)
        body = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [{"term": {"user_id": user_id}}],
                    "should": [
                        {"knn": {"embedding": {"vector": vec, "k": top_k}}},
                    ],
                }
            },
        }
        resp = self.client.search(index=self.memory_index, body=body)
        return [
            {
                "id": hit["_id"],
                "content": hit["_source"]["content"],
                "metadata": json.loads(hit["_source"].get("metadata", "{}")),
                "score": hit["_score"],
            }
            for hit in resp["hits"]["hits"]
        ]

    def load_all_memories(self, user_id: str) -> list[dict]:
        body = {
            "size": 1000,
            "query": {"term": {"user_id": user_id}},
        }
        resp = self.client.search(index=self.memory_index, body=body)
        return [
            {
                "id": hit["_id"],
                "content": hit["_source"]["content"],
                "metadata": json.loads(hit["_source"].get("metadata", "{}")),
            }
            for hit in resp["hits"]["hits"]
        ]


def _create_embedder(config):
    if config is None or config.provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=config.model if config else "text-embedding-3-small")

    if config.provider == "dashscope":
        from langchain_community.embeddings import DashScopeEmbeddings
        return DashScopeEmbeddings(model=config.model)

    raise ValueError(f"Unknown embedding provider: {config.provider}")
