#!/usr/bin/env python3
"""Ask a code graph where code is and what calls what. An explorer is a tool that somebody else
makes and that you install; parallax only connects to it. Off unless parallax.toml has an
`[explorer]` table.

  explorer.py "<question or names>"   ask it, with an index that is up to date
  explorer.py --setup [tool]          turn it on: the table, and the pointer for agents in CLAUDE.md
  explorer.py --off                   turn it off: takes both out again
  explorer.py --status                what is set, what is installed, and what is missing
  explorer.py --refresh               bring an index that exists up to date (the docs hook runs this)

Each question goes through here, because this is what holds the rules: the pinned version, telemetry
that the tool itself reports as off, an index that git ignores and that has seen the last edit.

One file in tools/explorers/ is one tool. It gives COMMAND, VERSION (the pin), INSTALL (the one
command, with {version}), INDEX (its folder at the top of the repository), ENV (what switches
telemetry off), VERSION_ARGS, TELEMETRY_ARGS, BUILD_ARGS, REFRESH_ARGS, ask_args(question),
telemetry_is_off(output) and problems(repo). Nothing else in parallax knows a tool's name."""
import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
MARKER = "docs/parallax/parallax.toml"
START, END = "<!-- parallax-explorer:start -->", "<!-- parallax-explorer:end -->"
POINTER = f"""{START}
## Finding code

To find code, or what calls it, ask the code graph: `python3 docs/parallax/tools/explorer.py "<question or names>"`.
For what code does not say (decisions, measured facts, recipes, how to test), read `docs/parallax/pages/agent-guide/`.
{END}
"""
TABLE = re.compile(r"(?m)^\[explorer\][^\n]*\n?(?:[ \t]*[\w-]+[ \t]*=[^\n]*\n?|[ \t]*\n)*")  # up to a comment or a table
INSTEAD = "Search the code yourself for now."


class Refused(Exception):
    """The explorer cannot be used now, and why."""


def connectors():
    return sorted(p.stem for p in (TOOLS / "explorers").glob("*.py"))


def connector(name):
    if name not in connectors():
        raise Refused(f"parallax.toml: [explorer] `tool` must be one of: {', '.join(connectors())}")
    spec = importlib.util.spec_from_file_location(f"explorer_{name}", TOOLS / "explorers" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def settings(repo):
    """The [explorer] table, or None when it is off."""
    try:
        with (repo / MARKER).open("rb") as f:
            return tomllib.load(f).get("explorer")
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise Refused(f"parallax.toml: cannot read it: {e}")


class Explorer:
    def __init__(self, repo, cfg):
        unknown = set(cfg) - {"tool", "version"}
        if unknown:
            raise Refused(f"parallax.toml: [explorer] unknown key `{sorted(unknown)[0]}` (known: tool, version)")
        self.repo, self.tool = repo, connector(cfg.get("tool"))
        self.version = cfg.get("version", self.tool.VERSION)
        if not re.fullmatch(r"\d+(\.\d+)+", str(self.version)):
            raise Refused("parallax.toml: [explorer] `version` must be one exact version, such as "
                          f"\"{self.tool.VERSION}\": a range would change under you")
        self.install = self.tool.INSTALL.format(version=self.version)

    def run(self, args, show=False):
        """The tool, always with telemetry switched off in its environment."""
        try:
            return subprocess.run([self.tool.COMMAND, *args], cwd=self.repo, env={**os.environ, **self.tool.ENV},
                                  stdin=subprocess.DEVNULL, stdout=None if show else subprocess.PIPE,
                                  stderr=None if show else subprocess.STDOUT, text=True, errors="replace")
        except OSError as e:
            raise Refused(f"cannot run {self.tool.COMMAND}: {e}")

    def installed(self):
        """The version on this computer, or None."""
        if not shutil.which(self.tool.COMMAND):
            return None
        found = re.search(r"\d+(\.\d+)+", self.run(self.tool.VERSION_ARGS).stdout)
        return found.group(0) if found else "unknown"

    def require(self):
        """Stops unless the pinned version is there and says itself that it sends nothing."""
        have = self.installed()
        if have is None:
            raise Refused(f"{self.tool.COMMAND} is not installed. A person can install it with:\n  {self.install}")
        if have != self.version:
            raise Refused(f"{self.tool.COMMAND} is version {have}, and this repository pins {self.version}. "
                          f"A person can change it with:\n  {self.install}")
        if not self.tool.telemetry_is_off(self.run(self.tool.TELEMETRY_ARGS).stdout):
            raise Refused(f"{self.tool.COMMAND} does not report its telemetry as off, so it is not started")

    def has_index(self):
        return (self.repo / self.tool.INDEX).is_dir()

    def ignored(self):
        """False only when git would take a file of the index, or holds one already."""
        inside = f"{self.tool.INDEX}/x"
        code = subprocess.run(["git", "-C", str(self.repo), "check-ignore", "-q", inside], capture_output=True).returncode
        held = subprocess.run(["git", "-C", str(self.repo), "ls-files", "--", self.tool.INDEX], capture_output=True, text=True)
        return code != 1 and not held.stdout.strip()

    def refresh(self):
        return self.run(self.tool.REFRESH_ARGS).returncode == 0

    def build(self):
        out = self.run(self.tool.BUILD_ARGS)
        if out.returncode or not self.has_index():
            raise Refused(f"{self.tool.COMMAND} could not build its index:\n{out.stdout.strip()[-800:]}")

    def ask(self, question):
        self.require()
        if not self.has_index():
            self.build()
        elif not self.refresh():
            print("explorer: the index could not be brought up to date: a recent edit can be missing.", file=sys.stderr)
        if not self.ignored():
            ignore = self.repo / self.tool.INDEX / ".gitignore"
            ignore.write_text("*\n")
            if not self.ignored():
                raise Refused(f"git holds files of {self.tool.INDEX}/. Take them out: git rm -r -q --cached {self.tool.INDEX}")
        sys.stdout.flush()
        return self.run(self.tool.ask_args(question), show=True).returncode


def pointer_of(repo):
    """The block in CLAUDE.md, or None."""
    path = repo / "CLAUDE.md"
    text = path.read_text() if path.is_file() else ""
    return text[text.index(START):text.index(END) + len(END)] + "\n" if START in text and END in text else None


def problems(repo):
    """For check_docs.py: what the repository's own files have wrong. It needs no tool installed,
    so it says the same on every computer and in CI."""
    cfg = settings(repo)
    if cfg is None:
        return []
    try:
        explorer = Explorer(repo, cfg)
    except Refused as e:
        return [str(e)]
    found = explorer.tool.problems(repo)
    if pointer_of(repo) != POINTER:
        found.append("CLAUDE.md: the pointer to the explorer is missing or changed: run "
                     "`python3 docs/parallax/tools/explorer.py --setup`")
    held = subprocess.run(["git", "-C", str(repo), "ls-files", "--", explorer.tool.INDEX], capture_output=True, text=True).stdout
    if held.strip():
        found.append(f"{explorer.tool.INDEX}: git holds the explorer's index: git rm -r -q --cached {explorer.tool.INDEX}")
    return found


def setup(repo, name):
    config = repo / MARKER
    cfg = settings(repo)
    if cfg is None:
        if not name and len(connectors()) != 1:
            raise Refused(f"name the tool: --setup {' or '.join(connectors())}")
        cfg = {"tool": name or connectors()[0]}
        cfg["version"] = connector(cfg["tool"]).VERSION
        table = f"\n[explorer]\ntool = \"{cfg['tool']}\"\nversion = \"{cfg['version']}\"   # the pin; a question refuses another version\n"
        config.write_text(config.read_text().rstrip("\n") + "\n" + table)
    elif name and name != cfg.get("tool"):
        raise Refused(f"parallax.toml has [explorer] with tool \"{cfg.get('tool')}\": run --off first")
    Explorer(repo, cfg)  # refuses a table that cannot work before CLAUDE.md is touched
    claude, now = repo / "CLAUDE.md", pointer_of(repo)
    if now != POINTER:
        text = claude.read_text() if claude.is_file() else ""
        claude.write_text(text.replace(now, POINTER) if now else (text.rstrip("\n") + "\n\n" if text.strip() else "") + POINTER)
    status(repo)
    if (repo / "docs/parallax/pages/agent-guide/map.md").is_file():
        print("map.md is not required with an explorer. Nothing is deleted: keep it, or take it out with its line in "
              "mkdocs.yml and its row in agent-guide/index.md.")
    return 0


def off(repo):
    config, claude, now = repo / MARKER, repo / "CLAUDE.md", pointer_of(repo)
    text = config.read_text()
    left = TABLE.sub("", text)
    if left != text:
        config.write_text(left.rstrip("\n") + "\n")
    if now:
        claude.write_text(claude.read_text().replace(now, "").rstrip("\n") + "\n")
    print("explorer: off. The tool and its index are still there; parallax did not install the tool.")
    return 0


def status(repo):
    cfg = settings(repo)
    if cfg is None:
        print(f"explorer: off. Known tools: {', '.join(connectors())}. Turn one on: explorer.py --setup <tool>")
        return 0
    explorer = Explorer(repo, cfg)
    print(f"explorer:  {explorer.tool.COMMAND}, version {explorer.version} pinned")
    try:
        explorer.require()
        print("installed: yes, the pinned version; it reports its telemetry as off")
        ready = True
    except Refused as e:
        print(f"installed: {e}")
        ready = False
    print(f"index:     {'there' if explorer.has_index() else 'not built yet: the first question builds it'}")
    wrong = problems(repo)
    for text in wrong:
        print(f"wrong:     {text}")
    return 0 if ready and not wrong else 1


def refresh(repo):
    """Quiet, and only for an index that is there: a hook must not start a first build."""
    cfg = settings(repo)
    if cfg is None:
        return 0
    explorer = Explorer(repo, cfg)
    if not explorer.has_index():
        return 0
    explorer.require()
    return 0 if explorer.refresh() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*")
    parser.add_argument("--setup", nargs="?", const="", metavar="TOOL")
    parser.add_argument("--off", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--repo", type=Path, default=TOOLS.parents[2], help=argparse.SUPPRESS)  # for the plugin's hook
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        if args.setup is not None:
            return setup(repo, args.setup)
        if args.off:
            return off(repo)
        if args.refresh:
            return refresh(repo)
        if args.status or not args.question:
            return status(repo)
        cfg = settings(repo)
        if cfg is None:
            raise Refused("parallax.toml has no [explorer] table, so it is off")
        return Explorer(repo, cfg).ask(" ".join(args.question))
    except Refused as e:
        print(f"explorer: {e}" + ("" if args.setup is not None or args.status else f"\n{INSTEAD}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
