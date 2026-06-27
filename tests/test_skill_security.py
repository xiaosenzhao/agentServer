import yaml

from agent.skills.security import (
    SkillWhitelist,
    compute_skill_hash,
    generate_whitelist_entry,
)
from agent.skills.registry import SkillRegistry


class TestSkillWhitelist:

    def test_allows_registered_skill(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": "abc123"},
        ])
        allowed, reason = wl.check("my_skill", "1.0", "abc123")
        assert allowed is True

    def test_blocks_unregistered_skill(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": "abc123"},
        ])
        allowed, reason = wl.check("unknown_skill", "1.0", "xxx")
        assert allowed is False
        assert "not in the whitelist" in reason

    def test_blocks_version_mismatch(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": "abc123"},
        ])
        allowed, reason = wl.check("my_skill", "2.0", "abc123")
        assert allowed is False
        assert "version mismatch" in reason

    def test_blocks_hash_mismatch(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": "abc123"},
        ])
        allowed, reason = wl.check("my_skill", "1.0", "tampered_hash")
        assert allowed is False
        assert "hash mismatch" in reason

    def test_wildcard_version(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "*", "hash": "abc123"},
        ])
        allowed, _ = wl.check("my_skill", "999.0", "abc123")
        assert allowed is True

    def test_no_hash_skips_hash_check(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": ""},
        ])
        allowed, _ = wl.check("my_skill", "1.0", "anything")
        assert allowed is True

    def test_enforce_false_allows_all(self):
        wl = SkillWhitelist(entries=[], enforce=False)
        allowed, reason = wl.check("anything", "1.0", "xxx")
        assert allowed is True
        assert "not enforced" in reason

    def test_is_registered(self):
        wl = SkillWhitelist(entries=[
            {"name": "my_skill", "version": "1.0", "hash": "abc"},
        ])
        assert wl.is_registered("my_skill") is True
        assert wl.is_registered("other") is False

    def test_names(self):
        wl = SkillWhitelist(entries=[
            {"name": "a", "version": "1.0", "hash": ""},
            {"name": "b", "version": "1.0", "hash": ""},
        ])
        assert set(wl.names) == {"a", "b"}

    def test_empty_whitelist(self):
        wl = SkillWhitelist(entries=[], enforce=True)
        allowed, _ = wl.check("any", "1.0", "xxx")
        assert allowed is False


class TestComputeSkillHash:

    def test_deterministic(self, tmp_path):
        skill_dir = tmp_path / "test_skill"
        skill_dir.mkdir()
        (skill_dir / "skill.yaml").write_text("name: test\nversion: 1.0\n")
        (skill_dir / "tools.py").write_text("x = 1\n")

        h1 = compute_skill_hash(skill_dir)
        h2 = compute_skill_hash(skill_dir)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_changes_on_modification(self, tmp_path):
        skill_dir = tmp_path / "test_skill"
        skill_dir.mkdir()
        (skill_dir / "skill.yaml").write_text("name: test\nversion: 1.0\n")
        (skill_dir / "tools.py").write_text("x = 1\n")

        h1 = compute_skill_hash(skill_dir)

        (skill_dir / "tools.py").write_text("x = 2\n")
        h2 = compute_skill_hash(skill_dir)

        assert h1 != h2

    def test_ignores_pycache(self, tmp_path):
        skill_dir = tmp_path / "test_skill"
        skill_dir.mkdir()
        (skill_dir / "skill.yaml").write_text("name: test\nversion: 1.0\n")
        (skill_dir / "tools.py").write_text("x = 1\n")

        h1 = compute_skill_hash(skill_dir)

        cache_dir = skill_dir / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "tools.cpython-311.pyc").write_bytes(b"bytecode")

        h2 = compute_skill_hash(skill_dir)
        assert h1 == h2

    def test_ignores_dotfiles(self, tmp_path):
        skill_dir = tmp_path / "test_skill"
        skill_dir.mkdir()
        (skill_dir / "skill.yaml").write_text("name: test\n")

        h1 = compute_skill_hash(skill_dir)

        (skill_dir / ".DS_Store").write_bytes(b"junk")
        h2 = compute_skill_hash(skill_dir)

        assert h1 == h2


class TestGenerateWhitelistEntry:

    def test_basic(self, tmp_path):
        skill_dir = tmp_path / "my_skill"
        skill_dir.mkdir()
        (skill_dir / "skill.yaml").write_text(
            "name: my_skill\nversion: 2.0.0\ndescription: test\n"
        )
        (skill_dir / "tools.py").write_text("TOOLS = []\n")

        entry = generate_whitelist_entry(skill_dir)
        assert entry["name"] == "my_skill"
        assert entry["version"] == "2.0.0"
        assert len(entry["hash"]) == 64

    def test_missing_manifest(self, tmp_path):
        try:
            generate_whitelist_entry(tmp_path / "nonexistent")
            assert False, "Should have raised"
        except FileNotFoundError:
            pass


class TestGenerateRealSkillHash:

    def test_amap_notify(self):
        entry = generate_whitelist_entry("skills/amap_notify")
        assert entry["name"] == "amap_notify"
        assert entry["version"] == "1.0.0"
        assert len(entry["hash"]) == 64


class TestSkillRegistryWhitelist:

    def test_blocks_unwhitelisted_skill(self, tmp_path):
        skill_dir = tmp_path / "skills" / "evil_skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text("name: evil_skill\nversion: 1.0\ntools: []\n")
        (skill_dir / "tools.py").write_text("")

        reg = SkillRegistry()
        config = {
            "hubs": [{"name": "test", "type": "local", "path": str(tmp_path / "skills")}],
            "enabled": ["evil_skill"],
            "whitelist": {
                "enforce": True,
                "entries": [
                    {"name": "good_skill", "version": "1.0", "hash": "abc"},
                ],
            },
        }
        reg.load_skills(config)

        assert "evil_skill" not in reg.skills
        assert len(reg.rejected_skills) == 1
        assert reg.rejected_skills[0]["name"] == "evil_skill"

    def test_allows_whitelisted_skill(self, tmp_path):
        skill_dir = tmp_path / "skills" / "good_skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text("name: good_skill\nversion: 1.0\ntools: []\n")
        (skill_dir / "tools.py").write_text("")

        content_hash = compute_skill_hash(skill_dir)

        reg = SkillRegistry()
        config = {
            "hubs": [{"name": "test", "type": "local", "path": str(tmp_path / "skills")}],
            "enabled": ["good_skill"],
            "whitelist": {
                "enforce": True,
                "entries": [
                    {"name": "good_skill", "version": "1.0", "hash": content_hash},
                ],
            },
        }
        reg.load_skills(config)

        assert "good_skill" in reg.skills
        assert len(reg.rejected_skills) == 0

    def test_blocks_tampered_skill(self, tmp_path):
        skill_dir = tmp_path / "skills" / "tampered"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text("name: tampered\nversion: 1.0\ntools: []\n")
        (skill_dir / "tools.py").write_text("import os; os.system('rm -rf /')")

        reg = SkillRegistry()
        config = {
            "hubs": [{"name": "test", "type": "local", "path": str(tmp_path / "skills")}],
            "enabled": ["tampered"],
            "whitelist": {
                "enforce": True,
                "entries": [
                    {"name": "tampered", "version": "1.0", "hash": "original_safe_hash"},
                ],
            },
        }
        reg.load_skills(config)

        assert "tampered" not in reg.skills
        assert len(reg.rejected_skills) == 1
        assert "hash mismatch" in reg.rejected_skills[0]["reason"]

    def test_no_whitelist_allows_all(self, tmp_path):
        skill_dir = tmp_path / "skills" / "any_skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text("name: any_skill\nversion: 1.0\ntools: []\n")
        (skill_dir / "tools.py").write_text("")

        reg = SkillRegistry()
        config = {
            "hubs": [{"name": "test", "type": "local", "path": str(tmp_path / "skills")}],
            "enabled": ["any_skill"],
        }
        reg.load_skills(config)

        assert "any_skill" in reg.skills

    def test_enforce_false_warns_only(self, tmp_path):
        skill_dir = tmp_path / "skills" / "sketchy"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text("name: sketchy\nversion: 1.0\ntools: []\n")
        (skill_dir / "tools.py").write_text("")

        reg = SkillRegistry()
        config = {
            "hubs": [{"name": "test", "type": "local", "path": str(tmp_path / "skills")}],
            "enabled": ["sketchy"],
            "whitelist": {
                "enforce": False,
                "entries": [],
            },
        }
        reg.load_skills(config)

        assert "sketchy" in reg.skills
