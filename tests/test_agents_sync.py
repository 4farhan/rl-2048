"""AGENTS.md (Codex) must stay in sync with CLAUDE.md (CLAUDE.md, "Working alongside Codex")."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agents_md_matches_claude_md():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_agents.py"), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + "\nFix: edit CLAUDE.md, then run python scripts/sync_agents.py"
