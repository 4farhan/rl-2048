"""Regenerate AGENTS.md (read by Codex) from CLAUDE.md, so the two never drift.

    python scripts/sync_agents.py          # rewrite AGENTS.md
    python scripts/sync_agents.py --check  # exit 1 if AGENTS.md is out of date (tests/test_agents_sync.py does this)

Edit CLAUDE.md, then run this. AGENTS.md = a short header + CLAUDE.md with the rules heading made agent-neutral.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = """<!-- Generated from CLAUDE.md by scripts/sync_agents.py. Don't edit by hand: edit CLAUDE.md and rerun it. -->
> **For Codex and other agents:** this file mirrors `CLAUDE.md`. Wherever it says "Claude", the rule applies to you too.
> Work in your own git worktree, on tasks that don't overlap with Claude's.

"""


def render(claude_md: str) -> str:
    return HEADER + claude_md.replace("## Rules for Claude", "## Rules for AI agents (Claude, Codex)")


def main() -> int:
    expected = render((ROOT / "CLAUDE.md").read_text())
    agents = ROOT / "AGENTS.md"
    if "--check" in sys.argv:
        if not agents.exists() or agents.read_text() != expected:
            print("AGENTS.md is out of date with CLAUDE.md. Run: python scripts/sync_agents.py")
            return 1
        print("AGENTS.md is in sync with CLAUDE.md")
        return 0
    agents.write_text(expected)
    print("wrote AGENTS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
