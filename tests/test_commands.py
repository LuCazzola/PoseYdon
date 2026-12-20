"""Commands the repo tells a reader to run: every tracked Markdown page and shell script
runs Python through `uv run`, and only the docs tools and the plugin tools in `.skills/*/tools/` take a plain `python3` (`.skills/meridian/RULES.md`, P4)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# `python` at a command's start (line, backtick, `$ `, `;`, `|`, `&&`, `(`) with an argument;
# `uv run python ...` and a bare mention such as `python3` in prose do not match.
BARE = re.compile(r"(?:^|[`;|&(])\s*(?:\$\s+)?(python3?(?:\.\d+)?)[ \t]+(?!(?:\./)?(?:docs/parallax|\.skills/[\w-]+)/tools/)(\S+)")


def test_python_runs_only_through_uv():
    files = subprocess.run(["git", "ls-files", "-z", "*.md", "*.sh"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split("\0")
    assert any(f.endswith(".sh") for f in files) and any(f.endswith(".md") for f in files)
    bare = [f"{name}:{n}: {line.strip()}" for name in filter(None, files)
            for n, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1)
            if BARE.search(line)]
    assert not bare, "run Python with `uv run` (only docs/parallax/tools/ and .skills/*/tools/ take a plain python3):\n" + "\n".join(bare)
