from __future__ import annotations

from agent.skills.loader import SkillLoader
from agent.skills.security import SkillWhitelist
from agent.skills.skill import Skill


class SkillSecurityError(Exception):
    """Raised when a skill fails whitelist verification."""


class SkillRegistry:
    """Manages loaded skills and their tools with whitelist enforcement."""

    def __init__(self):
        self.skills: dict[str, Skill] = {}
        self._loader = SkillLoader()
        self._whitelist: SkillWhitelist | None = None
        self._rejected: list[dict] = []

    def load_skills(self, config) -> None:
        hubs = config.get("hubs", [])
        enabled = config.get("enabled", [])
        whitelist_cfg = config.get("whitelist", {})

        if whitelist_cfg:
            self._whitelist = SkillWhitelist(
                entries=whitelist_cfg.get("entries", []),
                enforce=whitelist_cfg.get("enforce", True),
            )

        if not enabled:
            return

        for skill_name in enabled:
            if self._whitelist and self._whitelist.enforce:
                if not self._whitelist.is_registered(skill_name):
                    reason = f"skill '{skill_name}' is not in the whitelist, skipping"
                    self._rejected.append({"name": skill_name, "reason": reason})
                    print(f"[Security] BLOCKED: {reason}")
                    continue

            skill = self._find_skill(hubs, skill_name)
            if not skill:
                print(f"Warning: skill '{skill_name}' not found in any hub")
                continue

            if self._whitelist:
                allowed, reason = self._whitelist.check(
                    skill.name, skill.version, skill.content_hash(),
                )
                if not allowed:
                    self._rejected.append({
                        "name": skill_name,
                        "version": skill.version,
                        "reason": reason,
                    })
                    print(f"[Security] BLOCKED: {reason}")
                    continue

            skill.load_tools()
            self.skills[skill_name] = skill
            print(f"[Security] ALLOWED: skill '{skill.name}' v{skill.version} "
                  f"({len(skill.load_tools())} tools)")

        if self._rejected:
            print(f"[Security] {len(self._rejected)} skill(s) blocked by whitelist")

    def _find_skill(self, hubs: list[dict], skill_name: str) -> Skill | None:
        for hub in hubs:
            skill = self._loader.load_from_hub(hub, skill_name)
            if skill:
                return skill
        return None

    def get_all_tools(self) -> list:
        tools = []
        for skill in self.skills.values():
            tools.extend(skill.load_tools())
        return tools

    def get_all_tool_names(self) -> list[str]:
        return [t.name for t in self.get_all_tools()]

    def get_approval_tools(self) -> list[str]:
        result = []
        for skill in self.skills.values():
            result.extend(skill.approval_tools)
        return result

    def get_prompt_fragments(self) -> str:
        fragments = []
        for skill in self.skills.values():
            if skill.prompt:
                fragments.append(f"## Skill: {skill.name}\n{skill.prompt}")
        return "\n\n".join(fragments)

    @property
    def rejected_skills(self) -> list[dict]:
        return list(self._rejected)
