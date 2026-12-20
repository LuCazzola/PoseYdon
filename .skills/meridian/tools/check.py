"""Run this repository's checks from meridian.toml: the fast ones, or with --full the fast
ones and then the full ones. Every command runs; the exit status is 1 if any failed."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import tomllib
from pathlib import Path

MERIDIAN = Path(__file__).resolve().parents[1]
REPO = MERIDIAN.parents[1]  # the folder is <repo>/.skills/meridian


def commands(full: bool) -> list[str]:
    with (MERIDIAN / "meridian.toml").open("rb") as f:
        checks = tomllib.load(f).get("checks", {})
    return list(checks.get("fast", [])) + (list(checks.get("full", [])) if full else [])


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
        print("meridian: no checks configured in .skills/meridian/meridian.toml", file=sys.stderr)
        return 0
    failed = []
    for command in todo:
        start = time.monotonic()
        code = subprocess.run(command, shell=True, cwd=REPO).returncode
        print(f"meridian: {'ok  ' if code == 0 else 'FAIL'} {command}  ({time.monotonic() - start:.1f}s)", file=sys.stderr)
        if code != 0:
            failed.append(command)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
