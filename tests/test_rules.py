"""Written repo rules that a text scan can hold: design specs and plans are gitignored working notes
under `tmp/`, so no tracked file may send a reader to one (`.skills/azimuth/RULES.md`, P2); the public
docs hold no home path, email address, private IP, internal host name or credential; the library imports none of the tooling nor
names it, a dataset or one rig, in a string, and the docs tools import only the standard library; git tracks no vendor or derived data file; every
third-party module the library imports is a declared dependency of the wheel, an opt-in group's only where guarded; process, models, sampling and ops import none of
what the Generation contracts page says each knows nothing about; every tracked rig manifest names its joints, never indexes them; every `noqa` names its rule and its reason; no
comment block runs past three lines; no comment follows code in `src/`, `tools/` or `scripts/`; every numeric key in `configs/verify/verify.yaml` names its unit; the docs map names every
package, script and test file; `poseydon list` shows every registry the library defines; every package declares `__all__`
and each name it lists imports; every row of the rule table names its check, each test it cites exists and each test here
is cited; and the docs check passes."""

import ast
import importlib
import importlib.metadata
import importlib.util
import re
import subprocess
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path

import yaml

CITATION = re.compile(
    r"\b(?:design|parity) spec\b|\bspec (?:section|§) ?\d|draft of the spec"
    r"|\b(?-i:[Pp]lan [A-Z]\d?)\b|\btmp/(?:specs?|plans?)\b",
    re.IGNORECASE,
)
SCANNED = ("src", "configs", "scripts", "tools", "docs/parallax/pages", "README.md")
NOQA = re.compile(r"^#\s*noqa: [A-Z]+\d+(?:, ?[A-Z]+\d+)* - \S")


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
    r"|\b[\w.-]+@[\w.-]+:|\b[\w-]+\.(?:local|lan|internal)(?!\.?[\w-])"
    r"|\b(?:gh[pousr]_|github_pat_)\w{20,}|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def test_public_docs_hold_nothing_private():
    """The site is public (`.skills/azimuth/RULES.md`, P3): no home path, email address, private IPv4, ssh `user@host:` target,
    `.local`/`.lan`/`.internal` host name or credential-shaped token in its pages."""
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
    run with a bare `python3`, import only the standard library and each other. Nor does a library string
    (docstrings aside) name a path under `scripts/`, `tools/` or `tests/`, or a `data/<dataset>` folder,
    or start with a dataset's or a tracked rig's name: a pip install has none of them, and what one
    dataset or one character needs lives in configs and arguments."""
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
    datasets = {p.stem for p in (Path(__file__).resolve().parents[1] / "configs/data").glob("*.yaml")}
    assert datasets, "the scan found no dataset config under configs/data"
    rigs = _rig_names() | datasets
    rig = re.compile("(?:" + "|".join(map(re.escape, sorted(rigs, key=len, reverse=True))) + ")(?![a-z])")
    for path in (p for p in paths if p.parts[0] == "src"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            node.body[0].value
            for node in ast.walk(tree)
            if isinstance(node, DOCSTRING_OWNERS) and node.body and isinstance(node.body[0], ast.Expr)
        }
        found += [
            f"{path}:{node.lineno}: {match.group(0)!r}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docstrings
            for match in [*TOOLING_PATH.finditer(node.value), *filter(None, [rig.match(node.value)])]
        ]
    assert not found, "a library string names the tooling, a dataset or one rig:\n" + "\n".join(found)


def _distribution(spec):
    return re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9][\w.-]*", spec)[0]).lower()


def _guarded(tree):
    """Nodes inside a function body or inside the `try` of a handler that catches `ImportError`."""
    owners = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]
    for node in ast.walk(tree):
        caught = [n for h in getattr(node, "handlers", []) if h.type for n in ast.walk(h.type)]
        if any(isinstance(n, ast.Name) and n.id in ("ImportError", "ModuleNotFoundError") for n in caught):
            owners += node.body
    return {id(inner) for owner in owners for inner in ast.walk(owner)}


def test_library_imports_only_what_the_wheel_declares():
    """`pip install poseydon` brings only `[project] dependencies`, so every third-party module the library
    imports belongs to one of them. A package an opt-in dependency group provides (`wandb`, `transformers`,
    `fbx`) is imported only inside a function or a `try` that catches `ImportError`, never at module level."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {_distribution(spec) for spec in project["project"]["dependencies"]}
    opt_in = {_distribution(s) for group in project["dependency-groups"].values() for s in group if isinstance(s, str)}
    providers = importlib.metadata.packages_distributions()
    found, seen = [], set()
    for path in sorted((root / "src/poseydon").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        guarded = _guarded(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for top in {name.split(".")[0] for name in names} - sys.stdlib_module_names - {"poseydon"}:
                seen.add(top)
                dists = {_distribution(d) for d in providers.get(top, [top])}
                where = f"{path.relative_to(root)}:{node.lineno}: `{top}`"
                if dists & declared:
                    continue
                if not dists & opt_in:
                    found.append(f"{where} is in no [project] dependency nor dependency group")
                elif id(node) not in guarded:
                    found.append(f"{where} comes from a dependency group, imported at module level")
    assert {"numpy", "torch", "yaml"} <= seen, f"the scan found only {sorted(seen)}"
    assert not found, "a library import that `pip install poseydon` does not provide:\n" + "\n".join(found)


JOINT_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def _rig_names():
    """Each tracked rig's folder, and the word heading most of its manifest's joints and no other rig's:
    `Sabrecat` (`Sabrecat_LeftThigh_LThi_`) names a rig, `Bip` heads forty rigs' joints and names none."""
    from poseydon.core.skeleton import SkeletonManifest

    files = subprocess.run(["git", "ls-files", "-z", "--", "data/*/rigs/*/manifest.yaml"], capture_output=True,
                           check=True, text=True)
    heads = {}
    for path in (p for p in filter(None, files.stdout.split("\0")) if Path(p).exists()):
        manifest = SkeletonManifest.load(path)
        joints = {j for pair in manifest.facing for j in (pair.right, pair.left)} | set(manifest.foot_joints)
        joints |= {j for j in (manifest.promote_root, manifest.ground) if j}
        heads[Path(path).parent.name] = Counter(m.group(0) for j in joints if (m := JOINT_WORD.match(j))), len(joints)
    assert len(heads) > 50, f"the scan found only {len(heads)} rigs"
    owners = Counter(word for words, _ in heads.values() for word in words)
    return set(heads) | {w for words, n in heads.values() for w, k in words.items() if owners[w] == 1 and 2 * k > n}


MOTION_SIDE = (
    "poseydon.features", "poseydon.io", "poseydon.ingest", "poseydon.build", "poseydon.data", "poseydon.augment",
    "poseydon.export", "poseydon.conditioners", "poseydon.solvers", "poseydon.core.skeleton", "poseydon.core.topology",
    "poseydon.core.kinematics", "poseydon.core.torch_kinematics", "poseydon.core.animation", "poseydon.core.rotations",
    "poseydon.core.spec", "poseydon.core.authority",
)
# The "Knows nothing about" column of docs/parallax/pages/agent-guide/generation.md, as modules each layer may not
# import; `poseydon.models.base` is the denoiser contract every sampler and operation calls, not the network.
LAYERS = {
    "poseydon.process": (MOTION_SIDE, ()),
    "poseydon.models": (("poseydon.sampling",), ()),
    "poseydon.sampling": (("poseydon.ops",), ()),
    "poseydon.ops": (("poseydon.models",), ("poseydon.models.base",)),
}


def _within(name, prefixes):
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def test_layers_know_nothing_of_what_they_ignore():
    """Process, models, sampling (its controls included) and ops import none of what the Generation contracts page
    says each knows nothing about, read with `ast` from every `import` in their files, function bodies too."""
    src = Path(__file__).resolve().parents[1] / "src"
    found, scanned = [], 0
    for layer, (forbidden, contract) in LAYERS.items():
        for path in sorted((src / Path(*layer.split("."))).rglob("*.py")):
            scanned += 1
            package = ".".join(path.relative_to(src).with_suffix("").parts[:-1])
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    parts = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
                    base = ".".join([*parts, *filter(None, [node.module])])
                    names = [f"{base}.{alias.name}" for alias in node.names]
                else:
                    continue
                found += [f"{path.relative_to(src)}:{node.lineno}: {layer} imports `{name}`" for name in names
                          if _within(name, forbidden) and not _within(name, contract)]
    assert scanned >= 15, f"the scan found only {scanned} files in the layers"
    assert not found, "a layer imports what the Generation contracts page says it knows nothing about:\n" + "\n".join(found)


DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
TOOLING_PATH = re.compile(r"(?<![\w./-])(?:(?:scripts|tools|tests)/|data/[a-z]\w*)")


def test_tracked_manifests_name_their_joints():
    """Every tracked rig manifest loads, and the loader refuses a joint given as a number (or any non-string)
    wherever it reads one, so a manifest names its joints and never indexes them."""
    from poseydon.core.skeleton import ManifestError, SkeletonManifest

    files = subprocess.run(["git", "ls-files", "-z", "--", "data/*manifest.yaml"], capture_output=True, check=True,
                           text=True)
    paths = [p for p in filter(None, files.stdout.split("\0")) if Path(p).exists()]
    assert len(paths) > 50, f"the scan found only {len(paths)} manifests"
    found = []
    for path in paths:
        try:
            SkeletonManifest.load(path)
        except ManifestError as error:
            found.append(f"{path}: {error}")
    assert not found, "a tracked manifest does not load:\n" + "\n".join(found)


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


def test_every_noqa_gives_its_reason():
    """A deliberate lint exception names its rule code and, after ` - `, its reason."""
    files = subprocess.run(["git", "ls-files", "-z", "--", "*.py"], capture_output=True, check=True, text=True)
    found = []
    for path in filter(None, files.stdout.split("\0")):
        with tokenize.open(path) as source:
            comments = [t for t in tokenize.generate_tokens(source.readline) if t.type == tokenize.COMMENT]
        found += [
            f"{path}:{t.start[0]}: {t.string}"
            for t in comments
            if re.search(r"\bnoqa\b", t.string, re.IGNORECASE) and not NOQA.search(t.string)
        ]
    assert not found, "a noqa names its rule code, then ' - ' and the reason:\n" + "\n".join(found)


NOT_CODE = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING,
            tokenize.ENDMARKER}


def test_comment_blocks_stay_short():
    """A comment, when one is warranted, is at most three lines (`.skills/azimuth/RULES.md`, D3): no run of
    more than three consecutive comment-only lines in a tracked Python file outside `third_party`, `data` and
    `.skills/pulsar` (the pulsar plugin's own files, copied from its templates)."""
    files = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py", ":!third_party", ":!data", ":!.skills/pulsar"],
        capture_output=True, check=True, text=True,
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


def test_no_comment_follows_code():
    """No comment follows code on the same line in a tracked Python file under `src/`, `tools/` or `scripts/`
    (`.skills/azimuth/RULES.md`, D5); `# noqa` and `# type:` stay, because tools read them."""
    files = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/*.py", "tools/*.py", "scripts/*.py"], capture_output=True, check=True, text=True
    )
    paths = [p for p in filter(None, files.stdout.split("\0")) if Path(p).exists()]
    assert len(paths) >= 100, f"the scan found only {len(paths)} Python files"
    found = []
    for path in paths:
        with tokenize.open(path) as source:
            comments = [t for t in tokenize.generate_tokens(source.readline) if t.type == tokenize.COMMENT]
        found += [
            f"{path}:{t.start[0]}: {t.string}"
            for t in comments
            if t.line[: t.start[1]].strip() and not NOQA.search(t.string) and not re.match(r"^#\s*type:\s*\S", t.string)
        ]
    assert not found, "a comment after code; move it to a line above, or remove it:\n" + "\n".join(found)


VERIFY_KEY = re.compile(r"^([a-z_]+):\s*([^#\s]+)\s*(?:#(.*))?$")
VERIFY_UNIT = re.compile(r"fraction of (?:rig |mesh )?extent|\bdegrees\b|\bratio\b|matrix[- ]element|\bframes\b")


def test_verifier_bounds_state_their_unit():
    """Every numeric key in `configs/verify/verify.yaml` names its unit (fraction of rig extent, degrees, ratio,
    matrix-element difference, or frames for a count) in its own comment or the comment block right above it."""
    path = Path(__file__).resolve().parents[1] / "configs/verify/verify.yaml"
    lines = path.read_text().splitlines()
    numeric = {k for k, v in yaml.safe_load("\n".join(lines)).items() if isinstance(v, (int, float))}
    seen, found = set(), []
    for i, line in enumerate(lines):
        match = VERIFY_KEY.match(line)
        if not match or match[1] not in numeric:
            continue
        seen.add(match[1])
        block, j = [match[3] or ""], i - 1
        while j >= 0 and lines[j].startswith("#"):
            block.append(lines[j])
            j -= 1
        if not VERIFY_UNIT.search(" ".join(block)):
            found.append(f"{path.name}:{i + 1}: {match[1]}")
    assert seen == numeric, f"the line scan missed {sorted(numeric - seen)}"
    assert not found, "a verifier bound names no unit in its comment:\n" + "\n".join(found)


def test_docs_check_passes():
    """`docs/parallax/tools/check_docs.py` exits 0 from the repo root, so a pull request cannot name a
    missing path in the docs, drop a User Guide `Code:` line or leave an API stub out of step and pass the gate."""
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "docs/parallax/tools/check_docs.py"], cwd=root, capture_output=True,
                         text=True, check=False)
    assert run.returncode == 0, "the docs check failed:\n" + run.stdout + run.stderr


def test_map_names_every_package_script_and_test():
    """The agent guide's map names every package under `src/poseydon/`, every tracked file under `scripts/`
    and every tracked `tests/test_*.py`; a test file may go by its bare name inside the Tests row."""
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/parallax/pages/agent-guide/map.md").read_text(encoding="utf-8")
    files = subprocess.run(["git", "ls-files", "-z", "--", "src/poseydon", "scripts", "tests"], cwd=root,
                           capture_output=True, check=True, text=True).stdout.split("\0")
    parts = [Path(f).parts for f in files if f]
    packages = {f"src/poseydon/{p[2]}" for p in parts if len(p) == 4 and p[3] == "__init__.py"}
    scripts = {"/".join(p) for p in parts if p[0] == "scripts" and p[-1] != "__init__.py"}
    tests = {"/".join(p) for p in parts if len(p) == 2 and p[0] == "tests" and re.fullmatch(r"test_\w+\.py", p[1])}
    assert len(packages) >= 10 and scripts and len(tests) >= 5, "the scan found too few files to check"
    missing = [p for p in sorted(packages | scripts) if f"`{p}`" not in text]
    missing += [p for p in sorted(tests) if f"`{p}`" not in text and f"`{Path(p).name}`" not in text]
    assert not missing, "the map (docs/parallax/pages/agent-guide/map.md) does not name: " + ", ".join(missing)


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
        assert len(registry), f"`{kind}:` is empty: nothing registers into it"
        block = printed.split(f"\n{kind}:\n", 1)[1].split(":\n", 1)[0]
        assert all(f"  {name}\n" in block for name in registry.names()), f"`{kind}:` does not print its names"
    assert main(["list", "no_such_kind"]) == 2, "`poseydon list` accepts a kind it does not have"
    assert "sources" in capsys.readouterr().err, "an unknown kind's error does not name the known ones"


def test_every_package_declares_its_public_names():
    """Every package under `src/poseydon/` declares its public names in `__all__`, and each name it lists
    is an attribute of the package or one of its submodules, and a star import of it succeeds in this
    environment (an opt-in group's module is listed only when present)."""
    root = Path(__file__).resolve().parents[1]
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/poseydon/**/__init__.py", "src/poseydon/__init__.py"],
        cwd=root, capture_output=True, check=True, text=True,
    ).stdout
    paths = [p for p in listing.split("\0") if p]
    assert len(paths) >= 19, "the scan found too few packages to check"
    found = []
    for path in paths:
        module_name = ".".join(Path(path).relative_to("src").parent.parts)
        module = importlib.import_module(module_name)
        names = getattr(module, "__all__", None)
        if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
            found.append(f"{path}: declares no __all__ list of names")
            continue
        for name in names:
            if not hasattr(module, name) and importlib.util.find_spec(f"{module_name}.{name}") is None:
                found.append(f"{path}: lists {name!r}, which does not import")
        try:
            exec(f"from {module_name} import *", {})
        except ImportError as error:
            found.append(f"{path}: `from {module_name} import *` fails: {error}")
    assert not found, "a package's public names (__all__) are missing or do not import:\n" + "\n".join(found)


CHECK_KINDS = ("Lint", "Test", "Hook", "Review question", "Judgement:")


def test_every_rule_names_its_check():
    """Every row of `.skills/azimuth/RULES.md` names its check in its "Enforced by" column, every `test_*`
    a row cites is defined in a `tests/test_*.py`, and every test here is cited by a row (L6)."""
    root = Path(__file__).resolve().parents[1]
    text = (root / ".skills/azimuth/RULES.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        match = re.match(r"^\| ([A-Z]\d+) \|", line)
        if match:
            rows.append((match.group(1), line.strip().strip("|").split("|")[-1].strip()))
    assert len(rows) >= 30, f"the scan found only {len(rows)} rule rows in RULES.md"
    citing = {}
    for rule_id, cell in rows:
        for name in re.findall(r"`(test_\w+)`", cell):
            citing.setdefault(name, []).append(rule_id)
    defined, in_rules = set(), set()
    for path in sorted((root / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        }
        defined |= names
        if path.name == "test_rules.py":
            in_rules = names
    names_check, no_reason, no_test, undefined = [], [], [], []
    for rule_id, cell in rows:
        if not cell.startswith(CHECK_KINDS):
            names_check.append(
                f"{rule_id}: the Enforced by column names no check (Lint, Test, Hook, Review question or Judgement:)"
            )
        if cell.startswith("Judgement:") and not cell[len("Judgement:"):].strip():
            no_reason.append(f"{rule_id}: Judgement gives no reason")
        cited = re.findall(r"`(test_\w+)`", cell)
        if cell.startswith("Test") and not cited:
            no_test.append(f"{rule_id}: says Test but cites no test")
        for name in cited:
            if name not in defined:
                undefined.append(f"{rule_id}: cites `{name}`, which no tests/test_*.py defines")
    uncited = [f"tests/test_rules.py: `{name}` is cited by no row of RULES.md" for name in sorted(in_rules) if name not in citing]
    found = names_check + no_reason + no_test + undefined + uncited
    assert not found, "the rule table (.skills/azimuth/RULES.md) and the rule tests disagree:\n" + "\n".join(found)
