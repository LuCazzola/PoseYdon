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
command, with {version}), BIN (where that puts it, for a sandbox that hides ~/.local/bin), INDEX (its folder at the top of the repository), ENV (what switches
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
        return tomllib.loads((repo / MARKER).read_text()).get("explorer")
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise Refused(f"parallax.toml: cannot read it: {e}")


class Explorer:
    def __init__(self, repo, cfg):
        for key in set(cfg) - {"tool", "version"}:
            raise Refused(f"parallax.toml: [explorer] unknown key `{key}` (known: tool, version)")
        self.repo, self.tool = repo, connector(cfg.get("tool"))
        self.command = shutil.which(self.tool.COMMAND) or shutil.which(self.tool.COMMAND, path=os.path.expanduser(self.tool.BIN))
        self.version = cfg.get("version", self.tool.VERSION)
        if not re.fullmatch(r"\d+(\.\d+)+", str(self.version)):
            raise Refused("parallax.toml: [explorer] `version` must be one exact version, such as "
                          f"\"{self.tool.VERSION}\": a range would change under you")
        self.index = repo / self.tool.INDEX

    def run(self, args, show=False):
        """The tool, always with telemetry switched off in its environment."""
        pipes = {} if show else {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
        try:
            return subprocess.run([self.command or self.tool.COMMAND, *args], cwd=self.repo, env={**os.environ, **self.tool.ENV},
                                  stdin=subprocess.DEVNULL, text=True, errors="replace", **pipes)
        except OSError as e:
            raise Refused(f"cannot run {self.tool.COMMAND}: {e}")

    def require(self):
        """Stops unless the pinned version is there and says itself that it sends nothing."""
        command, install = self.tool.COMMAND, self.tool.INSTALL.format(version=self.version)
        if not self.command:
            raise Refused(f"{command} is not installed. A person can install it with:\n  {install}")
        found = re.search(r"\d+(\.\d+)+", self.run(self.tool.VERSION_ARGS).stdout)
        have = found.group(0) if found else "unknown"
        if have != self.version:
            raise Refused(f"{command} is version {have}, and this repository pins {self.version}. "
                          f"A person can change it with:\n  {install}")
        if not self.tool.telemetry_is_off(self.run(self.tool.TELEMETRY_ARGS).stdout):
            raise Refused(f"{command} does not report its telemetry as off, so it is not started")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, text=True)

    def held(self):
        """What to do about an index that git holds, or None."""
        if self.git("ls-files", "--", self.tool.INDEX).stdout:
            return f"git holds the explorer's index. Take it out: git rm -r -q --cached {self.tool.INDEX}"

    def refresh(self):
        return self.run(self.tool.REFRESH_ARGS).returncode == 0

    def ask(self, question):
        self.require()
        if self.held():
            raise Refused(self.held())
        if not self.index.is_dir():
            out = self.run(self.tool.BUILD_ARGS)
            if out.returncode or not self.index.is_dir():
                raise Refused(f"{self.tool.COMMAND} could not build its index:\n{out.stdout.strip()[-800:]}")
        elif not self.refresh():
            print("explorer: the index could not be brought up to date: a recent edit can be missing.", file=sys.stderr)
        if self.git("check-ignore", "-q", f"{self.tool.INDEX}/x").returncode == 1:
            (self.index / ".gitignore").write_text("*\n")
        return self.run(self.tool.ask_args(question), show=True).returncode


def pointer_of(repo):
    """The text of CLAUDE.md, and the block in it or None."""
    path = repo / "CLAUDE.md"
    text = path.read_text() if path.is_file() else ""
    return text, text[text.index(START):text.index(END) + len(END)] + "\n" if START in text and END in text else None


def problems(repo):
    """For check_docs.py: what the repository's own files have wrong. It needs no tool installed,
    so it says the same on every computer and in CI."""
    try:
        cfg = settings(repo)
        if cfg is None:
            return []
        explorer = Explorer(repo, cfg)
    except Refused as e:
        return [str(e)]
    found = explorer.tool.problems(repo)
    if pointer_of(repo)[1] != POINTER:
        found.append("CLAUDE.md: the pointer to the explorer is missing or changed: run "
                     "`python3 docs/parallax/tools/explorer.py --setup`")
    return found + [text for text in [explorer.held()] if text]


def setup(repo, name):
    config, cfg = repo / MARKER, settings(repo)
    if cfg is None:
        if not name and len(connectors()) != 1:
            raise Refused(f"name the tool: --setup {' or '.join(connectors())}")
        cfg = {"tool": name or connectors()[0]}
        config.write_text(f"{config.read_text().rstrip()}\n\n[explorer]\ntool = \"{cfg['tool']}\"\n"
                          f"version = \"{connector(cfg['tool']).VERSION}\"   # the pin; a question refuses another version\n")
    elif name and name != cfg.get("tool"):
        raise Refused(f"parallax.toml has [explorer] with tool \"{cfg.get('tool')}\": run --off first")
    Explorer(repo, cfg)  # refuses a table that cannot work before CLAUDE.md is touched
    text, now = pointer_of(repo)
    if now != POINTER:
        (repo / "CLAUDE.md").write_text(text.replace(now, POINTER) if now else f"{text.rstrip()}\n\n{POINTER}".lstrip())
    status(repo)
    if (repo / "docs/parallax/pages/agent-guide/map.md").is_file():
        print("map.md is not required with an explorer. Nothing is deleted: keep it, or take it out with its line in "
              "mkdocs.yml and its row in agent-guide/index.md.")
    return 0


def off(repo):
    config, (text, now) = repo / MARKER, pointer_of(repo)
    if settings(repo) is not None:
        config.write_text(TABLE.sub("", config.read_text()).rstrip() + "\n")
    if now:
        (repo / "CLAUDE.md").write_text(text.replace(now, "").rstrip() + "\n")
    print("explorer: off. The tool and its index are still there; parallax did not install the tool.")
    return 0


def status(repo):
    cfg = settings(repo)
    if cfg is None:
        print(f"explorer: off. Known tools: {', '.join(connectors())}. Turn one on: explorer.py --setup <tool>")
        return 0
    explorer, wrong = Explorer(repo, cfg), problems(repo)
    try:
        explorer.require()
        ready, said = True, "yes, the pinned version; it reports its telemetry as off"
    except Refused as e:
        ready, said = False, e
    print(f"explorer:  {explorer.tool.COMMAND}, version {explorer.version} pinned\ninstalled: {said}\n"
          f"index:     {'there' if explorer.index.is_dir() else 'not built yet: the first question builds it'}")
    print("".join(f"wrong:     {text}\n" for text in wrong), end="")
    return 0 if ready and not wrong else 1


def refresh(repo):
    """Quiet, and only for an index that is there: a hook must not start a first build."""
    cfg = settings(repo)
    explorer = Explorer(repo, cfg) if cfg is not None else None
    if not explorer or not explorer.index.is_dir():
        return 0
    explorer.require()
    return 0 if explorer.refresh() else 1


def ask(repo, question):
    cfg = settings(repo)
    if cfg is None:
        raise Refused("parallax.toml has no [explorer] table, so it is off")
    return Explorer(repo, cfg).ask(question)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*")
    parser.add_argument("--setup", nargs="?", const="", metavar="TOOL")
    for flag in ("--off", "--status", "--refresh"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--repo", type=Path, default=TOOLS.parents[2], help=argparse.SUPPRESS)  # for the plugin's hook
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        if args.setup is not None:
            return setup(repo, args.setup)
        for wanted, action in ((args.off, off), (args.refresh, refresh), (args.status or not args.question, status)):
            if wanted:
                return action(repo)
        return ask(repo, " ".join(args.question))
    except Refused as e:
        print(f"explorer: {e}" + ("\nSearch the code yourself for now." if args.question else ""), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
