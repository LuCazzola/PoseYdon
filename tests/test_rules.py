"""Written repo rules that a text scan can hold: design specs and plans are gitignored working notes
under `tmp/`, so no tracked file may send a reader to one (CLAUDE.md, "Repo notes"); the public
docs hold no home path, email address or private IP; the library imports none of the tooling and the
docs tools only the standard library; git tracks no vendor or derived data file; no comment block runs
past three lines; and `poseydon list` shows every registry the library defines."""

import ast
import importlib
import re
import subprocess
import sys
import tokenize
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


PRIVATE = re.compile(
    r"(?<![\w.~])/(?:home|Users)/[\w.-]+"
    r"|[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"|(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?![\d.]*\d)"
)


def test_public_docs_hold_nothing_private():
    """The site is public (CLAUDE.md): no home path, email address or private IPv4 in its pages."""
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


def test_imports_stay_on_their_side():
    """The library imports none of the tooling (the editable install would hide it), and the docs tools,
    run with a bare `python3`, import only the standard library and each other."""
    files = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/poseydon/*.py", "docs/parallax/tools/*.py"],
        capture_output=True, check=True, text=True,
    )
    paths = [Path(p) for p in filter(None, files.stdout.split("\0")) if Path(p).exists()]
    docs_tools = {p.stem for p in paths if p.parts[:3] == ("docs", "parallax", "tools")}
    assert docs_tools and len(paths) > len(docs_tools), "the scan found no library or no docs tool"
    found = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for top in {name.split(".")[0] for name in names}:
                if path.parts[0] == "src" and top in ("scripts", "tools", "tests"):
                    found.append(f"{path}:{node.lineno}: the library imports `{top}`")
                elif path.parts[0] == "docs" and top not in sys.stdlib_module_names | docs_tools:
                    found.append(f"{path}:{node.lineno}: a docs tool imports `{top}`")
    assert not found, "an import crosses a side:\n" + "\n".join(found)


HEAVY = re.compile(
    r"\.(?:fbx|bvh|glb|gltf|obj|usdz?|blend|npz|npy|pkl|pt|pth|ckpt|safetensors|onnx|h5)$", re.IGNORECASE
)
UNTRACKED = ("tmp/", "third_party/", "runs/", "out/", "artifacts/")
DATA_TRACKED = re.compile(
    r"data/(?:_raw/README\.md|truebones/(?:fbx_clips\.csv|rigs/[^/]+/manifest\.yaml|clips/[^/]+/[^/]+\.yaml))"
)


def test_no_vendor_or_derived_file_is_tracked():
    """Vendor files are licensed and never committed, and prepared clips, caches and weights are derived:
    git tracks no motion, mesh, array or weights file anywhere, nothing under the scratch and output
    folders, and under `data/` only the Truebones manifests, clip labels and clip index."""
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True, text=True)
    paths = list(filter(None, files.stdout.split("\0")))
    assert any(DATA_TRACKED.fullmatch(p) for p in paths), "the scan found no tracked Truebones label"
    found = [
        p for p in paths
        if HEAVY.search(p) or p.startswith(UNTRACKED) or (p.startswith("data/") and not DATA_TRACKED.fullmatch(p))
    ]
    assert not found, "tracked, but vendor-licensed or derived; `git rm --cached` it:\n" + "\n".join(found)


NOT_CODE = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING,
            tokenize.ENDMARKER}


def test_comment_blocks_stay_short():
    """A comment, when one is warranted, is at most three lines (CLAUDE.md, "Agent Behavior"): no run of
    more than three consecutive comment-only lines in a tracked Python file outside `third_party` and `data`."""
    files = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py", ":!third_party", ":!data"], capture_output=True, check=True, text=True
    )
    paths = [p for p in filter(None, files.stdout.split("\0")) if Path(p).exists()]
    assert len(paths) > 50, f"the scan found only {len(paths)} Python files"
    found = []
    for path in paths:
        with open(path, "rb") as f:
            tokens = list(tokenize.tokenize(f.readline))
        code = {line for t in tokens if t.type not in NOT_CODE for line in range(t.start[0], t.end[0] + 1)}
        lines = [t.start[0] for t in tokens if t.type == tokenize.COMMENT and t.start[0] not in code]
        runs = []
        for line in lines:
            if runs and line == runs[-1][-1] + 1:
                runs[-1].append(line)
            else:
                runs.append([line])
        found += [f"{path}:{run[0]}: {len(run)} lines" for run in runs if len(run) > 3]
    assert not found, "a comment block longer than three lines; cut it or move it into the docstring:\n" + "\n".join(found)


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
