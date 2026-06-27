from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class WhitelistEntry:
    name: str
    version: str
    hash: str


class SkillWhitelist:
    """Enforces that only pre-approved skills can be loaded."""

    def __init__(self, entries: list[dict] | None = None, enforce: bool = True):
        self.enforce = enforce
        self._entries: dict[str, WhitelistEntry] = {}
        for e in (entries or []):
            entry = WhitelistEntry(
                name=e["name"],
                version=str(e.get("version", "*")),
                hash=e.get("hash", ""),
            )
            self._entries[entry.name] = entry

    def check(self, name: str, version: str, content_hash: str) -> tuple[bool, str]:
        version = str(version)
        """Check if a skill is allowed to load.

        Returns (allowed, reason).
        """
        if not self.enforce:
            return True, "whitelist not enforced"

        entry = self._entries.get(name)
        if entry is None:
            return False, f"skill '{name}' is not in the whitelist"

        if entry.version != "*" and entry.version != version:
            return False, (
                f"skill '{name}' version mismatch: "
                f"whitelist={entry.version}, actual={version}"
            )

        if entry.hash and entry.hash != content_hash:
            return False, (
                f"skill '{name}' hash mismatch: "
                f"whitelist={entry.hash[:16]}..., actual={content_hash[:16]}..."
            )

        return True, "ok"

    def is_registered(self, name: str) -> bool:
        return name in self._entries

    @property
    def names(self) -> list[str]:
        return list(self._entries.keys())


def compute_skill_hash(skill_dir: str | Path) -> str:
    """Compute SHA-256 hash of all meaningful files in a skill directory.

    Hashes: skill.yaml + all .py files, sorted by name for determinism.
    """
    skill_dir = Path(skill_dir)
    hasher = hashlib.sha256()

    files = sorted(
        f for f in skill_dir.rglob("*")
        if f.is_file()
        and f.suffix in (".yaml", ".yml", ".py", ".txt")
        and not f.name.startswith(".")
        and "__pycache__" not in str(f)
    )

    for f in files:
        rel = f.relative_to(skill_dir)
        hasher.update(f"FILE:{rel}\n".encode())
        hasher.update(f.read_bytes())
        hasher.update(b"\n")

    return hasher.hexdigest()


def generate_whitelist_entry(skill_dir: str | Path) -> dict:
    """Generate a whitelist entry dict for a skill directory."""
    skill_dir = Path(skill_dir)
    manifest = skill_dir / "skill.yaml"
    if not manifest.exists():
        raise FileNotFoundError(f"skill.yaml not found in {skill_dir}")

    with open(manifest) as f:
        raw = yaml.safe_load(f) or {}

    return {
        "name": raw.get("name", skill_dir.name),
        "version": raw.get("version", "0.0.1"),
        "hash": compute_skill_hash(skill_dir),
    }
