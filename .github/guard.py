"""The scan behind the `guard` check: does this pull request need the owner's approval?

Runs from the base branch (`pull_request_target`), so a pull request cannot change it. The head is
read as data (`git diff`, `git show`), never run. A pull request is flagged when it touches an
owner-only path (`.github/owner-only.txt`), changes the synthetic corpora, or loosens a gate against
the point it branched from: fewer tests, more skips or expected failures, more `noqa`, a lint
configuration that does anything but tighten, or changed pytest settings or dependencies.
It counts text; it does not judge what a test asserts.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

CORPORA = ("tests/synthetic.py", "tests/synthetic_glb.py", "tests/test_cases.py",
           "configs/data/synthetic.yaml", "configs/data/synthetic_glb.yaml")
ESCAPES = re.compile(r"\b(skip|skipif|importorskip|xfail|SkipTest|add_marker)\b|pytest\.exit")
NOQA = re.compile(r"#\s*(ruff:|flake8:)?\s*noqa", re.IGNORECASE)
TESTS = re.compile(r"^\s*(async\s+)?def test_", re.MULTILINE)
PYTEST = re.compile(r"^\s*(import|from)\s+pytest\b", re.MULTILINE)
GROW_ONLY = ("select", "extend-select")
SHRINK_ONLY = ("ignore", "extend-ignore", "exclude", "extend-exclude",
               "per-file-ignores", "extend-per-file-ignores")
FROZEN = (("tool", "pytest"), ("tool", "uv"), ("build-system",), ("dependency-groups",),
          ("project", "dependencies"), ("project", "optional-dependencies"),
          ("project", "entry-points"))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def owned(path: str, patterns: list[str]) -> bool:
    parts = path.split("/")
    for pattern in patterns:
        if pattern.endswith("/") and "/" in pattern[:-1]:
            if path.startswith(pattern):
                return True
        elif pattern.endswith("/"):
            if pattern[:-1] in parts[:-1]:
                return True
        elif "/" in pattern:
            if path == pattern:
                return True
        elif parts[-1] == pattern:
            return True
    return False


def counts(sha: str) -> dict[str, int]:
    """Tests, escapes from a test and silenced lint lines in the Python files tracked at ``sha``."""
    out = {"tests": 0, "skips and expected failures": 0, "noqa comments": 0,
           "pytest imports outside tests": 0}
    for path in git("ls-tree", "-r", "--name-only", sha).splitlines():
        if not path.endswith(".py"):
            continue
        text, name = git("show", f"{sha}:{path}"), path.rsplit("/", 1)[-1]
        out["noqa comments"] += len(NOQA.findall(text))
        if name.startswith("test_") or name.endswith("_test.py"):
            out["tests"] += len(TESTS.findall(text))
        if path.startswith("tests/"):
            out["skips and expected failures"] += len(ESCAPES.findall(text))
        else:
            out["pytest imports outside tests"] += len(PYTEST.findall(text))
    return out


def looser(old: dict, new: dict) -> list[str]:
    """The keys of a ruff table that did anything but tighten."""
    found = []
    for key in sorted(set(old) | set(new)):
        was, now = old.get(key), new.get(key)
        if was == now:
            continue
        if key in GROW_ONLY and set(was or []) <= set(now or []):
            continue
        if key in SHRINK_ONLY and isinstance(now or {}, dict) and isinstance(was or {}, dict):
            if all(set(now[k]) <= set((was or {}).get(k, [])) for k in now or {}):
                continue
        elif key in SHRINK_ONLY and set(now or []) <= set(was or []):
            continue
        found.append(key)
    return found


def loosened(base: str, head: str) -> list[str]:
    found = []
    before, after = counts(base), counts(head)
    if after["tests"] < before["tests"]:
        found.append(f"tests: {before['tests']} -> {after['tests']}")
    for key in ("skips and expected failures", "noqa comments", "pytest imports outside tests"):
        if after[key] > before[key]:
            found.append(f"{key}: {before[key]} -> {after[key]}")
    old, new = (tomllib.loads(git("show", f"{sha}:pyproject.toml")) for sha in (base, head))
    for keys in FROZEN:
        was, now = old, new
        for key in keys:
            was, now = (was or {}).get(key), (now or {}).get(key)
        if was != now:
            found.append(f"{'.'.join(keys)} changed")
    old_ruff, new_ruff = (table.get("tool", {}).get("ruff", {}) for table in (old, new))
    old_lint, new_lint = old_ruff.pop("lint", {}), new_ruff.pop("lint", {})
    found += [f"tool.ruff.{key} changed" for key in looser(old_ruff, new_ruff)]
    found += [f"tool.ruff.lint.{key} changed" for key in looser(old_lint, new_lint)]
    return found


def main() -> int:
    head = os.environ["HEAD_SHA"]
    base = git("merge-base", os.environ["BASE_SHA"], head).strip()
    patterns = [line.strip() for line in Path(".github/owner-only.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    touched = git("diff", "--name-only", "--no-renames", base, head).splitlines()
    reasons = [f"owner-only path touched: {path}" for path in touched if owned(path, patterns)]
    reasons += [f"a second pyproject.toml: {path}" for path in touched if path.endswith("/pyproject.toml")]
    reasons += [f"the synthetic corpora changed: {path}" for path in touched if path in CORPORA]
    reasons += [f"a gate was loosened: {line}" for line in loosened(base, head)]
    for line in reasons:
        print(f"::warning::{line}")
    print("nothing needs the owner" if not reasons else f"{len(reasons)} reason(s) to ask the owner")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"flagged={'true' if reasons else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
