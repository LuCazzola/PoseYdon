"""Run this repository's checks from azimuth.toml: the fast ones, or with --full the fast
ones and then the full ones. Every command runs; the exit status is 1 if any failed.
A warning follows when the tests are large beside the code. It never changes the exit status."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import tomllib
from pathlib import Path

AZIMUTH = Path(__file__).resolve().parents[1]
REPO = AZIMUTH.parents[1]  # the folder is <repo>/.skills/azimuth


def commands(full: bool) -> list[str]:
    with (AZIMUTH / "azimuth.toml").open("rb") as f:
        checks = tomllib.load(f).get("checks", {})
    return list(checks.get("fast", [])) + (list(checks.get("full", [])) if full else [])


def warn_about_test_size() -> None:
    sys.dont_write_bytecode = True  # the checks leave no __pycache__ in the repository
    try:
        import count_tests
        text = count_tests.warning()
    except Exception as e:  # a warning must never fail the checks
        text = f"azimuth: the size of the tests was not counted: {e}"
    if text:
        print(text, file=sys.stderr)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="also run the full checks")
    p.add_argument("--list", action="store_true", help="print the commands and run nothing")
    a = p.parse_args()
    todo = commands(a.full)
    if a.list:
        print("\n".join(todo))
        return 0
    if not todo:
        print("azimuth: no checks configured in .skills/azimuth/azimuth.toml", file=sys.stderr)
    failed = []
    for command in todo:
        start = time.monotonic()
        code = subprocess.run(command, shell=True, cwd=REPO).returncode
        print(f"azimuth: {'ok  ' if code == 0 else 'FAIL'} {command}  ({time.monotonic() - start:.1f}s)", file=sys.stderr)
        if code != 0:
            failed.append(command)
    warn_about_test_size()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
