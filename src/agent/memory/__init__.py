from __future__ import annotations

from agent.memory.base import MemoryStore


def create_store(config) -> MemoryStore:
    backend = config.storage.backend

    if backend == "local_file":
        from agent.memory.local_file import LocalFileStore
        return LocalFileStore(config.storage.local_file)

    if backend == "redis":
        from agent.memory.redis_store import RedisStore
        return RedisStore(config.storage.redis, config.embedding)

    if backend == "opensearch":
        from agent.memory.opensearch_store import OpenSearchStore
        return OpenSearchStore(config.storage.opensearch, config.embedding)

    if backend == "chroma":
        from agent.memory.chroma_store import ChromaStore
        return ChromaStore(config.storage.chroma, config.embedding)

    raise ValueError(f"Unknown storage backend: {backend}")


__all__ = ["MemoryStore", "create_store"]
