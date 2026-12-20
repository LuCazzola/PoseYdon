#!/usr/bin/env python3
"""pulsar guard: a PreToolUse hook.

Blocks (exit 2):
  1. editing a protected file with a file-editing tool. Protected files are
     pulsar's own (below) plus `[protect] paths` in `.skills/pulsar/config.toml`,
     read as it is on the default branch so a session cannot shorten the list
  2. `git push` to the default branch, from a role that does not write code,
     or of a branch whose diff against the default branch touches a protected file
  3. in an agent session, a push to or a deletion of any branch outside `claude/`
     (every other branch is the human's), and a pull request whose base is not
     the constellation's target branch (PULSAR_TARGET)
  4. GitHub API writes outside the session's role: merging and commit statuses
     are for `review`; closing a milestone is for `plan`; every other milestone
     write and all branch-protection writes are for the human
  5. in an agent session, any MCP (connector) tool call: GitHub, Gmail, Drive and
     the rest act outside every rule here
  6. in an agent session, a command that names `api.github.com`, `GH_TOKEN` or
     `GITHUB_TOKEN`, or runs `gh auth token`: GitHub is reached through `gh` and
     `git`, never with the token directly (text only; a token per role is the
     hard limit)

The runner sets PULSAR_CAN (code | review | plan) for agent sessions; it is
unset in interactive sessions. Set PULSAR_HUMAN=1 in the environment Claude
Code starts in to bypass the guard. The guard catches drift; the hard boundary
is branch protection on GitHub.
"""
import json
import os
import re
import subprocess
import sys

PROTECTED = (
    ".skills/pulsar/RULES.md",
    ".skills/pulsar/PROTOCOL.md",
    ".skills/pulsar/WRITING.md",
    ".skills/pulsar/hooks/",
    ".skills/pulsar/agents/",
    ".skills/pulsar/constellations/",
    ".skills/pulsar/methods/",
    ".skills/pulsar/config.toml",
    ".claude/settings.json",
)
WRITE_METHOD = re.compile(r"(?:-X|--method)[\s=]*(POST|PUT|PATCH|DELETE)\b", re.I)
READ_METHOD = re.compile(r"(?:-X|--method)[\s=]*GET\b", re.I)
FIELD_FLAG = re.compile(r"(?:^|\s)(?:-f|-F|--field|--raw-field|--input)(?:\s|=)")


def matches(path, pattern):
    """A name with no `/` is that file at any depth; a single name ending in `/` is that
    folder at any depth; anything else is one path, or one folder, from the top."""
    parts = path.split("/")
    if "/" not in pattern:
        return parts[-1] == pattern
    if pattern.endswith("/") and "/" not in pattern[:-1]:
        return pattern[:-1] in parts[:-1]
    return path == pattern or (pattern.endswith("/") and path.startswith(pattern))


def project_paths(root):
    """`[protect] paths` from the default branch's config; the working copy's when there is none."""
    try:
        import tomllib
    except ImportError:
        return []
    text = git(root, "show", f"origin/{default_branch(root)}:.skills/pulsar/config.toml")
    if not text:
        try:
            with open(os.path.join(root, ".skills/pulsar/config.toml")) as handle:
                text = handle.read()
        except OSError:
            return []
    try:
        paths = tomllib.loads(text).get("protect", {}).get("paths", [])
    except ValueError:
        return []
    return [p for p in paths if isinstance(p, str) and p]


def is_protected(root, rel_path):
    rel_path = rel_path.replace(os.sep, "/")
    own = any(rel_path == p or (p.endswith("/") and rel_path.startswith(p)) for p in PROTECTED)
    return own or any(matches(rel_path, p) for p in project_paths(root))


def git(root, *args):
    result = subprocess.run(
        ["git", "-C", root, *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def default_branch(root):
    ref = git(root, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    return ref.split("/", 1)[1] if "/" in ref else "main"


def block(reason):
    print(f"pulsar guard: {reason}", file=sys.stderr)
    sys.exit(2)


def check_edit(root, tool_input):
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not path:
        return
    rel = os.path.relpath(os.path.realpath(os.path.join(root, path)), os.path.realpath(root))
    if is_protected(root, rel):
        block(f"{rel} is a protected file (see .skills/pulsar/RULES.md).")


def check_push(root, command, can):
    if not re.search(r"\bgit\b[^|;&]*\bpush\b", command):
        return
    if can and can != "code":
        block(f"a '{can}' session does not push code.")
    base = default_branch(root)
    current = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    push_args = re.split(r"\bpush\b", command, maxsplit=1)[1]
    push_args = re.split(r"[|;&]", push_args, maxsplit=1)[0].split()
    refspecs = [a for a in push_args if not a.startswith("-")][1:]  # drop the remote
    targets = [r.split(":")[-1].lstrip("+") for r in refspecs] or [current]
    targets = [t.replace("refs/heads/", "") for t in targets]
    if base in targets or "HEAD" in targets and current == base:
        block(f"pushing to the default branch '{base}' is not allowed; open a pull request.")
    if can:  # an agent owns only the branches it makes; a deletion is a push too
        resolved = [current if t == "HEAD" else t for t in targets]
        foreign = [t for t in resolved if not t.startswith("claude/")]
        if foreign:
            block("agents push and delete only branches under claude/: " + ", ".join(foreign))
    changed = git(root, "diff", "--name-only", f"origin/{base}...HEAD").splitlines()
    touched = [f for f in changed if is_protected(root, f)]
    if touched:
        block("this branch changes protected files: " + ", ".join(touched))


def check_github(command, can):
    for part in re.split(r"[|;&\n]+", command):
        if re.search(r"\bgh\s+pr\s+merge\b", part) and can != "review":
            block("only the reviewer merges pull requests.")
        if can and re.search(r"\bgit\s+branch\s+(-\S*[dD]\S*|--delete)\b", part):
            names = [a for a in part.split("branch", 1)[1].split() if not a.startswith("-")]
            if any(not n.startswith(("claude/", "origin/claude/")) for n in names):
                block("agents delete only branches under claude/.")
        if not re.search(r"\bgh\s+api\b", part):
            continue
        is_write = bool(WRITE_METHOD.search(part)) or (
            bool(FIELD_FLAG.search(part)) and not READ_METHOD.search(part)
        )
        if not is_write:
            continue
        ref = re.search(r"/git/refs/heads/(\S+)", part)
        if can and ref and not ref.group(1).strip("'\"").startswith("claude/"):
            block("agents change and delete only branches under claude/.")
        target = os.environ.get("PULSAR_TARGET", "")
        base = re.search(r"\bbase=['\"]?([^\s'\"]+)", part)
        if can and target and base and re.search(r"/pulls\b", part) and base.group(1) != target:
            block(f"this constellation's pull requests target '{target}', not '{base.group(1)}'.")
        if re.search(r"/protection\b|/rulesets\b", part):
            block("branch protection is changed by the human only.")
        if re.search(r"/pulls/\d+/merge\b|/statuses/", part) and can != "review":
            block("only the reviewer merges pull requests and posts commit statuses.")
        if re.search(r"/milestones\b", part):
            closing = (
                can == "plan"
                and "state=closed" in part
                and not re.search(r"\b(title|description|due_on)=", part)
            )
            if not closing:
                block("milestones belong to the human; the planner may only close a finished one.")


def main():
    if os.environ.get("PULSAR_HUMAN") == "1":
        return
    try:
        event = json.load(sys.stdin)
    except ValueError:
        return
    root = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()
    can = os.environ.get("PULSAR_CAN", "")
    tool_input = event.get("tool_input") or {}
    tool = event.get("tool_name") or ""
    if tool.startswith("mcp__"):
        # A connector (GitHub, Gmail, Drive...) acts outside every rule above, and issue text on
        # a public repository can be written by anyone: an agent session uses none.
        if can:
            block(f"agent sessions use no connector ({tool}); work through git and gh.")
        return
    if tool == "Bash":
        command = tool_input.get("command", "")
        check_push(root, command, can)
        check_github(command, can)
        check_raw_api(command, can)
    else:
        check_edit(root, tool_input)


def check_raw_api(command, can):
    """The rules above read `gh` and `git` commands. An agent reaching GitHub's API another way
    (curl, wget, a script) would pass them, so an agent session reaches it only through `gh`."""
    if can and re.search(r"api\.github\.com|GH_TOKEN|GITHUB_TOKEN|\bgh\s+auth\s+token\b", command):
        block("agent sessions reach GitHub only through gh and git, never with the token directly.")


if __name__ == "__main__":
    main()
