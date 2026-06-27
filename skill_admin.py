#!/usr/bin/env python3
"""Skill whitelist administration tool.

Usage:
    python skill_admin.py hash <skill_dir>          # 计算 skill 的 hash
    python skill_admin.py verify <skill_dir>         # 校验 skill 是否匹配白名单
    python skill_admin.py list                       # 列出白名单中所有 skill
    python skill_admin.py register <skill_dir>       # 生成白名单条目并追加到 config.yaml
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import yaml

from agent.skills.security import (
    SkillWhitelist,
    compute_skill_hash,
    generate_whitelist_entry,
)


def cmd_hash(args):
    """Compute and print the hash for a skill directory."""
    entry = generate_whitelist_entry(args.skill_dir)
    print(f"Skill:   {entry['name']}")
    print(f"Version: {entry['version']}")
    print(f"Hash:    {entry['hash']}")
    print()
    print("Add to config.yaml whitelist.entries:")
    print(f"      - name: {entry['name']}")
    print(f'        version: "{entry["version"]}"')
    print(f'        hash: "{entry["hash"]}"')


def cmd_verify(args):
    """Verify a skill against the whitelist in config.yaml."""
    config_path = args.config
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    skills_cfg = raw.get("skills", {})
    whitelist_cfg = skills_cfg.get("whitelist", {})

    if not whitelist_cfg:
        print("No whitelist configured in", config_path)
        sys.exit(1)

    whitelist = SkillWhitelist(
        entries=whitelist_cfg.get("entries", []),
        enforce=True,
    )

    entry = generate_whitelist_entry(args.skill_dir)
    allowed, reason = whitelist.check(entry["name"], entry["version"], entry["hash"])

    if allowed:
        print(f"PASS: skill '{entry['name']}' v{entry['version']} matches whitelist")
    else:
        print(f"FAIL: {reason}")
        print(f"  Actual hash: {entry['hash']}")
        sys.exit(1)


def cmd_list(args):
    """List all skills in the whitelist."""
    config_path = args.config
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    skills_cfg = raw.get("skills", {})
    whitelist_cfg = skills_cfg.get("whitelist", {})
    enforce = whitelist_cfg.get("enforce", True)
    entries = whitelist_cfg.get("entries", [])

    print(f"Whitelist enforce: {enforce}")
    print(f"Registered skills: {len(entries)}")
    print()

    if not entries:
        print("  (empty)")
        return

    for e in entries:
        version = e.get("version", "*")
        h = e.get("hash", "(no hash)")
        print(f"  {e['name']:20s}  v{version:8s}  {h[:16]}...")


def cmd_register(args):
    """Generate whitelist entry and append to config.yaml."""
    config_path = args.config
    entry = generate_whitelist_entry(args.skill_dir)

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    skills_cfg = raw.setdefault("skills", {})
    whitelist_cfg = skills_cfg.setdefault("whitelist", {"enforce": True, "entries": []})
    entries = whitelist_cfg.setdefault("entries", [])

    existing = next((e for e in entries if e["name"] == entry["name"]), None)
    if existing:
        old_hash = existing.get("hash", "")
        existing["version"] = entry["version"]
        existing["hash"] = entry["hash"]
        action = "UPDATED"
        if old_hash == entry["hash"]:
            print(f"Skill '{entry['name']}' already registered with same hash, no changes.")
            return
    else:
        entries.append(entry)
        action = "ADDED"

    with open(config_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print(f"{action}: {entry['name']} v{entry['version']}")
    print(f"  Hash: {entry['hash']}")
    print(f"  Written to: {config_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Skill whitelist administration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hash = sub.add_parser("hash", help="Compute skill hash")
    p_hash.add_argument("skill_dir", help="Path to skill directory")
    p_hash.set_defaults(func=cmd_hash)

    p_verify = sub.add_parser("verify", help="Verify skill against whitelist")
    p_verify.add_argument("skill_dir", help="Path to skill directory")
    p_verify.set_defaults(func=cmd_verify)

    p_list = sub.add_parser("list", help="List whitelist entries")
    p_list.set_defaults(func=cmd_list)

    p_register = sub.add_parser("register", help="Register skill into whitelist")
    p_register.add_argument("skill_dir", help="Path to skill directory")
    p_register.set_defaults(func=cmd_register)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
