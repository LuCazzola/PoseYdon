"""The scan behind the `guard` check: does this pull request need the owner's approval?

Runs from the base branch (`pull_request_target`), so a pull request cannot change it. The head is
read as data (`git diff`, `git show`), never run. A pull request is flagged when it touches an
owner-only path (`.github/owner-only.txt`) or loosens a gate against the point it branched from:
fewer tests, more skips or expected failures, more `noqa`, a changed lint or pytest configuration
that drops a rule or adds an exclusion, or a line removed from the synthetic corpora's declarations.
It counts text; it does not judge what a test asserts.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

CODE = ("src", "tests", "scripts", "tools")
DECLARATIONS = ("tests/synthetic.py", "tests/synthetic_glb.py", "tests/test_cases.py")
ESCAPES = re.compile(r"\b(skip|skipif|importorskip|xfail|SkipTest|add_marker)\b|pytest\.exit")
NOQA = re.compile(r"#\s*(ruff:|flake8:)?\s*noqa", re.IGNORECASE)
TESTS = re.compile(r"^\s*(async\s+)?def test_", re.MULTILINE)
GROW_ONLY = ("select", "extend-select")
SHRINK_ONLY = ("ignore", "extend-ignore", "exclude", "extend-exclude")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def owned(path: str, patterns: list[str]) -> bool:
    parts = path.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            if pattern[:-1] in parts[:-1]:
                return True
        elif "/" in pattern:
            if path == pattern:
                return True
        elif parts[-1] == pattern:
            return True
    return False


def counts(sha: str) -> dict[str, int]:
    """How many tests, escapes from a test and silenced lint lines the tree at ``sha`` holds."""
    out = {"tests": 0, "skips and expected failures": 0, "noqa comments": 0}
    for path in git("ls-tree", "-r", "--name-only", sha, "--", *CODE).splitlines():
        if not path.endswith(".py"):
            continue
        text = git("show", f"{sha}:{path}")
        out["noqa comments"] += len(NOQA.findall(text))
        if path.startswith("tests/"):
            out["tests"] += len(TESTS.findall(text))
            out["skips and expected failures"] += len(ESCAPES.findall(text))
    return out


def settings(sha: str) -> tuple[dict, dict]:
    """The ruff and pytest tables of ``pyproject.toml`` at ``sha``."""
    tool = tomllib.loads(git("show", f"{sha}:pyproject.toml")).get("tool", {})
    return tool.get("ruff", {}), tool.get("pytest", {})


def lint_loosened(old: dict, new: dict, where: str) -> list[str]:
    found = []
    for key in GROW_ONLY:
        if gone := sorted(set(old.get(key, [])) - set(new.get(key, []))):
            found.append(f"{where}{key} lost {gone}")
    for key in SHRINK_ONLY:
        if added := sorted(set(new.get(key, [])) - set(old.get(key, []))):
            found.append(f"{where}{key} gained {added}")
    for key in ("per-file-ignores", "extend-per-file-ignores"):
        was, now = old.get(key, {}), new.get(key, {})
        if wider := sorted(k for k in now if set(now[k]) - set(was.get(k, []))):
            found.append(f"{where}{key} gained {wider}")
    return found


def loosened(base: str, head: str) -> list[str]:
    found = []
    before, after = counts(base), counts(head)
    if after["tests"] < before["tests"]:
        found.append(f"tests: {before['tests']} -> {after['tests']}")
    for key in ("skips and expected failures", "noqa comments"):
        if after[key] > before[key]:
            found.append(f"{key}: {before[key]} -> {after[key]}")
    (old_ruff, old_pytest), (new_ruff, new_pytest) = settings(base), settings(head)
    found += lint_loosened(old_ruff, new_ruff, "tool.ruff.")
    found += lint_loosened(old_ruff.get("lint", {}), new_ruff.get("lint", {}), "tool.ruff.lint.")
    if old_pytest != new_pytest:
        found.append("tool.pytest changed")
    for line in git("diff", "--numstat", "--no-renames", base, head, "--", *DECLARATIONS).splitlines():
        _, removed, path = line.split("\t")
        if removed != "0":
            found.append(f"{path}: {removed} line(s) removed or changed")
    return found


def main() -> int:
    head = os.environ["HEAD_SHA"]
    base = git("merge-base", os.environ["BASE_SHA"], head).strip()
    patterns = [line.strip() for line in Path(".github/owner-only.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    touched = git("diff", "--name-only", "--no-renames", base, head).splitlines()
    reasons = [f"owner-only path touched: {path}" for path in touched if owned(path, patterns)]
    reasons += [f"a gate was loosened: {line}" for line in loosened(base, head)]
    for line in reasons:
        print(f"::warning::{line}")
    print("nothing needs the owner" if not reasons else f"{len(reasons)} reason(s) to ask the owner")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"flagged={'true' if reasons else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
