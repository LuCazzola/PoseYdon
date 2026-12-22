#!/usr/bin/env python3
"""Preview the docs site with Zensical, or run its strict build with --build. Needs only Python:
uses uvx when present, otherwise a private venv in docs/parallax/.venv. With uvx, the tool folder
is docs/parallax/.uv-tools unless UV_TOOL_DIR says otherwise, so a sandboxed run writes nothing
to the folder in the home directory where other projects' tools live.

Before it builds or serves, it writes pages/ideas.md from azimuth's ideas table (tools/ideas.py),
when the repository has one. `--build -d <dir>` puts the built site in <dir>; Zensical itself
always builds into docs/parallax/site."""
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

import ideas

PARALLAX = Path(__file__).resolve().parents[1]
CONFIG = PARALLAX / "mkdocs.yml"
PINS = PARALLAX / "requirements.txt"
VENV = PARALLAX / ".venv"
UV_TOOLS = PARALLAX / ".uv-tools"
SITE = PARALLAX / "site"
BIN = VENV / ("Scripts" if os.name == "nt" else "bin")


def zensical_command():
    uvx = shutil.which("uvx")
    if uvx:
        return [uvx, "--with-requirements", str(PINS), "zensical"]
    stamp = VENV / "requirements.txt"
    if not stamp.is_file() or stamp.read_text() != PINS.read_text():
        print("First run: installing the docs tools into docs/parallax/.venv", file=sys.stderr)
        venv.create(VENV, with_pip=True, clear=True)
        subprocess.run([str(BIN / "python"), "-m", "pip", "install", "-q", "-r", str(PINS)], check=True)
        stamp.write_text(PINS.read_text())
    return [str(BIN / "zensical")]


def split_site_dir(args):
    """The value of -d (or --site-dir), and the other arguments."""
    rest, target = [], None
    it = iter(args)
    for arg in it:
        if arg in ("-d", "--site-dir"):
            target = next(it, None)
        else:
            rest.append(arg)
    return target, rest


def main():
    args = sys.argv[1:]
    build = "--build" in args
    target, extra = split_site_dir([a for a in args if a != "--build"])
    ideas.write_page(PARALLAX)
    mode = ["build", "--strict", "--clean"] if build else ["serve"]
    command = zensical_command() + mode + ["-f", str(CONFIG)] + extra
    try:
        env = {"UV_TOOL_DIR": str(UV_TOOLS), **os.environ}
        code = subprocess.run(command, env=env).returncode
    except KeyboardInterrupt:
        return 0
    except FileNotFoundError:
        print(f"Could not run {command[0]}: delete docs/parallax/.venv and try again", file=sys.stderr)
        return 1
    if build and code == 0 and SITE.is_dir():
        target = Path(target or tempfile.mkdtemp(prefix="parallax-site-"))
        if target.resolve() != SITE.resolve():
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(SITE), str(target))
        print(f"site: {target}")
    return code


if __name__ == "__main__":
    sys.exit(main())
