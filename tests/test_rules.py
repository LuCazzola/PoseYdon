"""Written repo rules (`.skills/meridian/RULES.md`) that a scan can hold: the library never imports
the tooling (P1); design specs and plans are gitignored working notes under `tmp/`, so no tracked
file may send a reader to one (P2); the public docs hold no home path, email address or private IP
(P3); and `poseydon list` shows every registry the library defines."""

import ast
import importlib
import re
import subprocess
from pathlib import Path

CITATION = re.compile(
    r"\b(?:design|parity) spec\b|\bspec (?:section|§) ?\d|draft of the spec"
    r"|\b(?-i:[Pp]lan [A-Z]\d?)\b|\btmp/(?:specs?|plans?)\b",
    re.IGNORECASE,
)
SCANNED = ("src", "configs", "scripts", "tools", "docs/parallax/pages", "README.md")


def test_library_never_imports_the_tooling():
    tooling = {"tools", "scripts", "tests", "configs", "data"}
    found = []
    for path in sorted(Path("src/poseydon").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
            found += [f"{path}:{node.lineno}: {n}" for n in names if n.split(".")[0] in tooling]
    assert found == [], "the library imports the tooling:\n" + "\n".join(found)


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


PRIVATE = re.compile(
    r"(?<![\w.~])/(?:home|Users)/[\w.-]+"
    r"|[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"|(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?![\d.]*\d)"
)


def test_public_docs_hold_nothing_private():
    """The site is public (RULES.md, P3): no home path, email address or private IPv4 in its pages."""
    files = subprocess.run(
        ["git", "ls-files", "-z", "--", "docs/parallax/pages", "README.md"], capture_output=True, check=True, text=True
    )
    paths = list(filter(None, files.stdout.split("\0")))
    assert any(p.endswith(".md") for p in paths), "the scan found no docs pages"
    found = [
        f"{path}: {m.group(0)!r}"
        for path in paths
        if Path(path).exists()
        for m in PRIVATE.finditer(Path(path).read_text(encoding="utf-8", errors="replace"))
    ]
    assert not found, "private detail on the public site:\n" + "\n".join(found)


def test_list_prints_every_registry(capsys):
    """`poseydon list` prints every registry the library defines, each with its names."""
    from poseydon.cli import main, registries

    src = Path(__file__).resolve().parents[1] / "src"
    defined = {}
    for path in sorted((src / "poseydon").rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
            if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "Registry":
                module = ".".join(path.relative_to(src).with_suffix("").parts)
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                defined[f"{module}.{target.id}"] = getattr(importlib.import_module(module), target.id)
    assert len(defined) >= 20, f"the scan found only {sorted(defined)}"
    listed = registries()
    missing = [name for name, registry in defined.items() if not any(registry is r for r in listed.values())]
    assert not missing, "`poseydon list` leaves out: " + ", ".join(missing)
    assert main(["list"]) == 0
    printed = "\n" + capsys.readouterr().out
    for kind, registry in listed.items():
        assert f"\n{kind}:\n" in printed, f"`poseydon list` prints no `{kind}:` heading"
        block = printed.split(f"\n{kind}:\n", 1)[1].split(":\n", 1)[0]
        assert all(f"  {name}\n" in block for name in registry.names()), f"`{kind}:` does not print its names"
