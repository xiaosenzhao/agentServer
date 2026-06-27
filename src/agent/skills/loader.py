from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from agent.skills.skill import Skill


class SkillLoader:
    """Loads skills from different hub types: local, git, http."""

    def load_from_hub(self, hub_config: dict, skill_name: str) -> Skill | None:
        hub_type = hub_config.get("type", "local")

        if hub_type == "local":
            return self._load_local(hub_config, skill_name)
        elif hub_type == "git":
            return self._load_git(hub_config, skill_name)
        else:
            print(f"Warning: unsupported hub type '{hub_type}', skipping")
            return None

    def _load_local(self, hub_config: dict, skill_name: str) -> Skill | None:
        base_path = Path(hub_config["path"])
        skill_dir = base_path / skill_name
        if not skill_dir.exists():
            return None
        if not (skill_dir / "skill.yaml").exists():
            return None
        return Skill.from_dir(skill_dir)

    def _load_git(self, hub_config: dict, skill_name: str) -> Skill | None:
        url = hub_config["url"]
        branch = hub_config.get("branch", "main")
        cache_dir = Path.home() / ".cache" / "agent_skills" / _url_to_dirname(url)

        if not cache_dir.exists():
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", "--branch", branch, url, str(cache_dir)],
                    capture_output=True, check=True, timeout=60,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
                print(f"Warning: failed to clone {url}: {e}")
                return None
        else:
            try:
                subprocess.run(
                    ["git", "-C", str(cache_dir), "pull", "--ff-only"],
                    capture_output=True, timeout=30,
                )
            except Exception:
                pass

        skill_dir = cache_dir / skill_name
        if not skill_dir.exists() or not (skill_dir / "skill.yaml").exists():
            return None
        return Skill.from_dir(skill_dir)


def _url_to_dirname(url: str) -> str:
    return url.rstrip("/").split("/")[-1].replace(".git", "")
