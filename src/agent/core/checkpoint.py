"""File-based checkpoint saver for LangGraph.

Stores checkpoint data as JSON files under a configurable directory.
Each thread gets a subdirectory with checkpoint, writes, and blob files.
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
    WRITES_IDX_MAP,
)


class FileCheckpointer(BaseCheckpointSaver[str]):

    def _thread_dir(self, thread_id: str) -> Path:
        safe = thread_id.replace("/", "_").replace("\\", "_")
        d = self.base_dir / safe
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _checkpoints_file(self, thread_id: str) -> Path:
        return self._thread_dir(thread_id) / "checkpoints.json"

    def _writes_file(self, thread_id: str) -> Path:
        return self._thread_dir(thread_id) / "writes.json"

    def _blobs_file(self, thread_id: str) -> Path:
        return self._thread_dir(thread_id) / "blobs.json"

    def __init__(self, base_dir: str = "data/checkpoints", **kwargs):
        super().__init__(**kwargs)
        self.base_dir = Path(base_dir)
        self._lock = __import__("threading").Lock()

    def _read_json(self, path: Path) -> dict:
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}

    def _write_json(self, path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp.replace(path)

    def _dumps(self, obj: Any) -> list:
        """Serialize via serde, convert bytes to base64 for JSON storage."""
        import base64
        type_str, raw_bytes = self.serde.dumps_typed(obj)
        return [type_str, base64.b64encode(raw_bytes).decode()]

    def _loads(self, pair: list) -> Any:
        """Deserialize from JSON-stored pair."""
        import base64
        type_str, b64 = pair
        return self.serde.loads_typed((type_str, base64.b64decode(b64)))

    # ── Core interface ──

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")

        checkpoints = self._read_json(self._checkpoints_file(thread_id))
        ns_data = checkpoints.get(checkpoint_ns, {})
        if not ns_data:
            return None

        checkpoint_id = get_checkpoint_id(config)
        if checkpoint_id:
            entry = ns_data.get(checkpoint_id)
        else:
            if not ns_data:
                return None
            checkpoint_id = max(ns_data.keys())
            entry = ns_data[checkpoint_id]

        if not entry:
            return None

        checkpoint_data = self._loads(entry["checkpoint"])
        metadata = self._loads(entry["metadata"])
        parent_id = entry.get("parent_id")

        blobs = self._read_json(self._blobs_file(thread_id))
        channel_values = self._load_blobs(thread_id, checkpoint_ns, checkpoint_data.get("channel_versions", {}), blobs)

        writes_all = self._read_json(self._writes_file(thread_id))
        writes_key = f"{checkpoint_ns}:{checkpoint_id}"
        raw_writes = writes_all.get(writes_key, {})
        pending_writes = [
            (w["task_id"], w["channel"], self._loads(w["value"]))
            for w in raw_writes.values()
        ]

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint={**checkpoint_data, "channel_values": channel_values},
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            thread_ids = [d.name for d in self.base_dir.iterdir() if d.is_dir()] if self.base_dir.exists() else []
        else:
            thread_ids = [config["configurable"]["thread_id"]]

        config_checkpoint_ns = config["configurable"].get("checkpoint_ns") if config else None

        for thread_id in thread_ids:
            checkpoints = self._read_json(self._checkpoints_file(thread_id))
            blobs = self._read_json(self._blobs_file(thread_id))
            writes_all = self._read_json(self._writes_file(thread_id))

            for ns, ns_data in checkpoints.items():
                if config_checkpoint_ns is not None and ns != config_checkpoint_ns:
                    continue

                for checkpoint_id in sorted(ns_data.keys(), reverse=True):
                    if before and (before_id := get_checkpoint_id(before)) and checkpoint_id >= before_id:
                        continue

                    entry = ns_data[checkpoint_id]
                    metadata = self._loads(entry["metadata"])

                    if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                        continue

                    if limit is not None:
                        if limit <= 0:
                            return
                        limit -= 1

                    checkpoint_data = self._loads(entry["checkpoint"])
                    channel_values = self._load_blobs(thread_id, ns, checkpoint_data.get("channel_versions", {}), blobs)

                    writes_key = f"{ns}:{checkpoint_id}"
                    raw_writes = writes_all.get(writes_key, {})
                    pending_writes = [
                        (w["task_id"], w["channel"], self._loads(w["value"]))
                        for w in raw_writes.values()
                    ]

                    parent_id = entry.get("parent_id")
                    yield CheckpointTuple(
                        config={"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": checkpoint_id}},
                        checkpoint={**checkpoint_data, "channel_values": channel_values},
                        metadata=metadata,
                        parent_config=(
                            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
                            if parent_id else None
                        ),
                        pending_writes=pending_writes,
                    )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"]["checkpoint_ns"]
        checkpoint_id = checkpoint["id"]
        parent_id = config["configurable"].get("checkpoint_id")

        c = checkpoint.copy()
        values: dict[str, Any] = c.pop("channel_values")

        with self._lock:
            blobs = self._read_json(self._blobs_file(thread_id))
            for k, v in new_versions.items():
                blob_key = f"{checkpoint_ns}:{k}:{v}"
                if k in values:
                    blobs[blob_key] = self._dumps(values[k])
                else:
                    blobs[blob_key] = ["empty", ""]
            self._write_json(self._blobs_file(thread_id), blobs)

            checkpoints = self._read_json(self._checkpoints_file(thread_id))
            checkpoints.setdefault(checkpoint_ns, {})
            checkpoints[checkpoint_ns][checkpoint_id] = {
                "checkpoint": self._dumps(c),
                "metadata": self._dumps(get_checkpoint_metadata(config, metadata)),
                "parent_id": parent_id,
            }
            self._write_json(self._checkpoints_file(thread_id), checkpoints)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._lock:
            writes_all = self._read_json(self._writes_file(thread_id))
            outer_key = f"{checkpoint_ns}:{checkpoint_id}"
            writes_all.setdefault(outer_key, {})

            for idx, (c, v) in enumerate(writes):
                inner_idx = WRITES_IDX_MAP.get(c, idx)
                inner_key = f"{task_id}:{inner_idx}"
                if inner_idx >= 0 and inner_key in writes_all[outer_key]:
                    continue
                writes_all[outer_key][inner_key] = {
                    "task_id": task_id,
                    "channel": c,
                    "value": self._dumps(v),
                    "task_path": task_path,
                }

            self._write_json(self._writes_file(thread_id), writes_all)

    def delete_thread(self, thread_id: str) -> None:
        import shutil
        d = self._thread_dir(thread_id)
        if d.exists():
            shutil.rmtree(d)

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _load_blobs(self, thread_id: str, checkpoint_ns: str, versions: dict, blobs: dict | None = None) -> dict[str, Any]:
        if blobs is None:
            blobs = self._read_json(self._blobs_file(thread_id))
        result: dict[str, Any] = {}
        for k, ver in versions.items():
            blob_key = f"{checkpoint_ns}:{k}:{ver}"
            if blob_key not in blobs:
                continue
            vv = blobs[blob_key]
            if vv[0] == "empty":
                continue
            result[k] = self._loads(vv)
        return result
