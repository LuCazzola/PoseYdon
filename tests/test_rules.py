"""Written repo rules that a text scan can hold: design specs and plans are gitignored working notes
under `tmp/`, so no tracked file may send a reader to one (CLAUDE.md, "Repo notes")."""

import re
import subprocess
from pathlib import Path

CITATION = re.compile(
    r"\b(?:design|parity) spec\b|\bspec (?:section|§) ?\d|draft of the spec"
    r"|\b(?-i:[Pp]lan [A-Z]\d?)\b|\btmp/(?:specs?|plans?)\b",
    re.IGNORECASE,
)
SCANNED = ("src", "configs", "scripts", "tools", "docs/parallax/pages", "README.md")


def test_no_file_cites_a_working_note():
    files = subprocess.run(["git", "ls-files", "-z", "--", *SCANNED], capture_output=True, check=True, text=True)
    found = []
    for path in filter(None, files.stdout.split("\0")):
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        # A citation wraps across a docstring or a `#` comment block as often as not.
        flat = re.sub(r"[ \t]*\n[ \t]*(?:#+[ \t]?)?", " ", text)
        found += [f"{path}: {m.group(0)!r}" for m in CITATION.finditer(flat)]
    assert not found, "cites a spec or plan nobody can read; inline the reasoning:\n" + "\n".join(found)
