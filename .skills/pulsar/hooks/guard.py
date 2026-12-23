#!/usr/bin/env python3
"""pulsar guard: a PreToolUse hook.

In an agent session (the runner sets PULSAR_CAN) each case below is refused (exit 2).

A session a person started works as it does in a repository without pulsar: the guard lets
every case below pass, but two. An edit of one of pulsar's own files (the list PROTECTED) and
`pulsar approve` change what the agents do or what merges, so the guard asks the person for
a yes on that one action. In a session that shows no permission question
(`bypassPermissions`) those two are refused.

The cases:
  1. editing a protected file with a file-editing tool. Protected files are
     pulsar's own (below), the sibling plugins' tools and settings (SIBLINGS, for agent
     sessions only), plus `[protect] paths` in `.skills/pulsar/config.toml`, read as it is
     on the default branch so a session cannot shorten the list. In an agent session also
     any file outside the working copy, but the temp folder. The runner denies the Bash
     sandbox writes to the same files, so a command cannot change them either
  2. `git push` to the default branch, from a role that does not write code,
     or of a branch whose diff against the default branch touches a protected file
  3. in an agent session, a push to or a deletion of any branch that is not an agent's
     work branch, `agents/pulsar/<agent>/<name>` (every other branch is the human's, and
     a collection branch such as `agents/pulsar/main` changes only by a merged pull
     request), and a pull request whose base is not the constellation's target branch
     (PULSAR_TARGET)
  4. GitHub API writes outside the session's role: merging and commit statuses
     are for `review`; closing a milestone is for `plan`; every other milestone
     write and all branch-protection writes are for the human
  5. in an agent session, any connector (MCP) tool call: a connector acts outside
     every rule here
  6. in an agent session, a command that names `api.github.com`, `GH_TOKEN`,
     `GITHUB_TOKEN`, `GH_CONFIG_DIR` or a git `credential`, or runs `gh auth` to read,
     change or add a login: GitHub is reached through `gh` and
     `git`, never with the token directly
  7. a merge by the reviewer of a pull request the owner keeps: one into a branch
     of `[merge] owner_branches`, or one that touches a path of `[merge] owner_merges`

  8. `pulsar approve`, which posts the owner's approval of a pull request

The runner sets PULSAR_CAN (code | review | plan) for agent sessions; it is
unset in interactive sessions. Set PULSAR_HUMAN=1 in the environment Claude
Code starts in to skip those two questions too. The guard reads the text of a command, so it
catches drift, not intent. The hard boundaries are branch protection on GitHub, the
agents' own GitHub App with a token per session and role (or a personal token per role),
the Bash sandbox and permission rules that keep secrets from the session, and the runner
starting agent sessions without connectors.
"""
import json
import os
import re
import stat
import subprocess
import sys
import tempfile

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
    ".github/workflows/pulsar-owner.yml",
)
# The sibling plugins' files that decide what passes, kept from agent sessions only: azimuth's
# rules, settings, tools and git hook; parallax's settings, tools and dependencies. Not
# `mkdocs.yml`: agents add each new page to its nav.
SIBLINGS = (
    ".skills/azimuth/azimuth.toml",
    ".skills/azimuth/RULES.md",
    ".skills/azimuth/tools/",
    ".githooks/",
    "docs/parallax/parallax.toml",
    "docs/parallax/tools/",
    "docs/parallax/requirements.txt",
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


def project_config(root):
    """config.toml as it is on the default branch, so a session cannot change what binds it;
    the working copy's when the default branch has none."""
    try:
        import tomllib
    except ImportError:
        return {}
    text = git(root, "show", f"origin/{default_branch(root)}:.skills/pulsar/config.toml")
    if not text:
        try:
            with open(os.path.join(root, ".skills/pulsar/config.toml")) as handle:
                text = handle.read()
        except OSError:
            return {}
    try:
        return tomllib.loads(text)
    except ValueError:
        return {}


def strings(values):
    return [v for v in values if isinstance(v, str) and v] if isinstance(values, list) else []


def project_paths(root):
    """`[protect] paths`: the files only the human changes, on top of pulsar's own."""
    return strings(project_config(root).get("protect", {}).get("paths", []))


def check_owner_merge(root, number):
    """`[merge]` names what the owner merges. The reviewer approves such a pull request and
    leaves it. Asking GitHub costs a call, so it happens only when the lists are not empty."""
    merge = project_config(root).get("merge", {})
    branches, paths = strings(merge.get("owner_branches", [])), strings(merge.get("owner_merges", []))
    if not (branches or paths):
        return

    def ask(path, query):
        result = subprocess.run(["gh", "api", f"repos/{{owner}}/{{repo}}/pulls/{number}{path}", "--jq", query],
                                cwd=root, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            block(f"could not read pull request #{number} to check who merges it; it stays open.")
        return result.stdout.split("\n")

    base = ask("", ".base.ref")[0].strip()
    if base in branches:
        block(f"'{base}' is an owner branch: the owner merges pull request #{number}. Post the status and leave it open.")
    touched = [f for f in ask("/files?per_page=100", ".[].filename") if f and any(matches(f, p) for p in paths)]
    if touched:
        block(f"the owner merges pull request #{number}: it changes {', '.join(touched[:5])}. Post the status and leave it open.")


def is_protected(root, rel_path, agent=True):
    rel_path = rel_path.replace(os.sep, "/")
    own = any(rel_path == p or (p.endswith("/") and rel_path.startswith(p)) for p in PROTECTED + (SIBLINGS if agent else ()))
    return own or any(matches(rel_path, p) for p in project_paths(root))


def small_file(path):
    """The text of a plain file that is no link, or ""."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
            return os.fsdecode(handle.read(10_000)) if stat.S_ISREG(os.fstat(handle.fileno()).st_mode) else ""
    except OSError:
        return ""


def git(root, *args):
    """Git's answer about a folder, or "". The guard runs outside the sandbox, and a command can name a
    repository that the session made: its configuration could name programs that git starts. So
    git gets a git folder made for this question, with no configuration, and takes only the
    objects and the branches from the repository."""
    top = os.path.realpath(root)
    while not os.path.lexists(os.path.join(top, ".git")):
        if top == os.path.dirname(top):
            return ""
        top = os.path.dirname(top)
    own = os.path.join(top, ".git")
    if os.path.isfile(own):  # a second working tree
        own = os.path.join(top, small_file(own).removeprefix("gitdir:").strip())
    common = os.path.join(own, small_file(os.path.join(own, "commondir")).strip())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    with tempfile.TemporaryDirectory(prefix="pulsar-git-") as made:
        for name, text in (("config", "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"),
                           ("HEAD", small_file(os.path.join(own, "HEAD")))):
            with open(os.path.join(made, name), "w", errors="surrogateescape") as handle:
                handle.write(text)
        for name in ("objects", "refs", "packed-refs", "shallow"):
            if os.path.exists(os.path.join(common, name)):
                os.symlink(os.path.realpath(os.path.join(common, name)), os.path.join(made, name))
        env.update(GIT_DIR=made, GIT_WORK_TREE=top, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1")
        try:
            result = subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True, check=False, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def default_branch(root):
    ref = git(root, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    return ref.split("/", 1)[1] if "/" in ref else "main"


NO_QUESTIONS = False  # the session runs in a mode that shows no permission question: refuse instead


def work_branch(name):
    """An agent's own branch: `agents/pulsar/<agent>/<name>`. One level up, `agents/pulsar/<name>`
    is a collection branch, which the agents' pull requests merge into: nobody pushes to it.
    `claude/` is the prefix of installs made before, kept while their branches are open."""
    name = name.strip("'\"").removeprefix("origin/")
    return name.startswith("claude/") or (name.startswith("agents/pulsar/") and name.count("/") >= 3)


def block(reason):
    """Refuse in an agent session. In a session a person started, ask that person: a session
    with nobody to answer (`claude -p`) cannot say yes, so the action does not happen there."""
    if os.environ.get("PULSAR_CAN") or NO_QUESTIONS:
        print(f"pulsar guard: {reason}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "ask",
        "permissionDecisionReason": f"pulsar guard: {reason} Say yes if you want this."}}))
    sys.exit(0)


def check_edit(root, tool_input, can):
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not path:
        return
    rel = os.path.relpath(os.path.realpath(os.path.join(root, path)), os.path.realpath(root))
    if not can:  # a person's session: only pulsar's own files, which decide what the agents do
        rel = rel.replace(os.sep, "/")
        if any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in PROTECTED):
            block(f"{rel} is one of pulsar's own files: it decides what the agents do.")
        return
    if rel == ".." or rel.startswith(".." + os.sep):
        # Outside the working copy a file-editing tool could change Claude Code's own settings,
        # its hooks included, for this session and the person's. The temp folder stays open.
        full = os.path.realpath(os.path.join(root, path))
        if not full.startswith(os.path.realpath(tempfile.gettempdir()) + os.sep):
            block(f"agent sessions edit files inside the working copy only, not {full}.")
        return
    if is_protected(root, rel):
        block(f"{rel} is a protected file (see .skills/pulsar/RULES.md).")


def push_folder(root, cwd, command):
    """Where the push runs: the folder of `git -C <dir>` or of a leading `cd <dir> &&`, else the
    session's working directory. In a `git worktree` that is not the main checkout, and the
    branch pushed is that folder's."""
    named = re.search(r"\bgit\s+-C\s+(\"[^\"]+\"|'[^']+'|\S+)[^|;&]*\bpush\b", command) \
        or re.match(r"\s*cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|]+)\s*(?:&&|;)", command)
    folder = os.path.join(cwd or root, os.path.expanduser(named.group(1).strip("\"'"))) if named else (cwd or root)
    return folder if git(folder, "rev-parse", "--git-dir") else root


def check_push(root, command, can, cwd=""):
    if not re.search(r"\bgit\b[^|;&]*\bpush\b", command):
        return
    if can and can != "code":
        block(f"a '{can}' session does not push code.")
    base = default_branch(root)
    root = push_folder(root, cwd, command)
    current = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    push_args = re.split(r"\bpush\b", command[re.search(r"\bgit\b[^|;&]*\bpush\b", command).start():], maxsplit=1)[1]
    push_args = re.split(r"[|;&]", push_args, maxsplit=1)[0].split()
    refspecs = [a for a in push_args if not a.startswith("-")][1:]  # drop the remote
    targets = [r.split(":")[-1].lstrip("+") for r in refspecs] or [current]
    targets = [t.replace("refs/heads/", "") for t in targets]
    if base in targets or "HEAD" in targets and current == base:
        block(f"pushing to the default branch '{base}' is not allowed; open a pull request.")
    if can:  # an agent owns only the branches it makes; a deletion is a push too
        resolved = [current if t == "HEAD" else t for t in targets]
        foreign = [t for t in resolved if not work_branch(t)]
        if foreign:
            block("agents push and delete only their work branches, agents/pulsar/<agent>/<name>: " + ", ".join(foreign))
    changed = git(root, "diff", "--name-only", f"origin/{base}...HEAD").splitlines()
    touched = [f for f in changed if is_protected(root, f, bool(can))]
    if touched:
        block("this branch changes protected files: " + ", ".join(touched))


def check_github(command, can, root="."):
    for part in re.split(r"[|;&\n]+", command):
        if re.search(r"\bpulsar\s+approve\b", part):
            block("`pulsar approve` is the owner's command; an agent session does not approve.")
        if re.search(r"\bgh\s+pr\s+merge\b", part) and can != "review":
            block("only the reviewer merges pull requests.")
        merged = re.search(r"/pulls/(\d+)/merge\b", part) or re.search(r"\bgh\s+pr\s+merge\s+(?:-\S+\s+)*#?(\d+)", part)
        if merged and can == "review":
            check_owner_merge(root, merged.group(1))
        if can and re.search(r"\bgit\s+branch\s+(-\S*[dD]\S*|--delete)\b", part):
            names = [a for a in part.split("branch", 1)[1].split() if not a.startswith("-")]
            if any(not work_branch(n) for n in names):
                block("agents delete only their work branches, agents/pulsar/<agent>/<name>.")
        if not re.search(r"\bgh\s+api\b", part):
            continue
        is_write = bool(WRITE_METHOD.search(part)) or (
            bool(FIELD_FLAG.search(part)) and not READ_METHOD.search(part)
        )
        if not is_write:
            continue
        ref = re.search(r"/git/refs/heads/(\S+)", part)
        if can and ref and not work_branch(ref.group(1)):
            block("agents change and delete only their work branches, agents/pulsar/<agent>/<name>.")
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
    global NO_QUESTIONS
    NO_QUESTIONS = event.get("permission_mode") == "bypassPermissions"
    root = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()
    can = os.environ.get("PULSAR_CAN", "")
    tool_input = event.get("tool_input") or {}
    tool = event.get("tool_name") or ""
    if tool.startswith("mcp__"):
        # A connector (mail, files, GitHub...) acts outside every rule above, and on a public
        # repository anyone can write the issue text an agent reads: an agent session uses none.
        if can:
            block(f"agent sessions use no connector ({tool}); work through git and gh.")
        return
    if tool == "Bash":
        command = tool_input.get("command", "")
        if not can:  # a person's session: git and gh work as they do without pulsar
            if re.search(r"\bpulsar\s+approve\b", command):
                block("`pulsar approve` posts the owner's approval of a pull request, with no review.")
            return
        check_push(root, command, can, event.get("cwd") or "")
        check_github(command, can, root)
        check_raw_api(command, can)
    else:
        check_edit(root, tool_input, can)


def check_raw_api(command, can):
    """The rules above read `gh` and `git` commands. An agent that reached GitHub's API another
    way (curl, a script) would pass them, so an agent session reaches it only through `gh`."""
    if can and re.search(r"api\.github\.com|GH_TOKEN|GITHUB_TOKEN|GH_CONFIG_DIR|\bgh\s+auth\s+(token|login|refresh|switch|setup-git)\b"
                         r"|\bcredential\b", command):
        block("agent sessions reach GitHub only through gh and git, never with the token directly.")


if __name__ == "__main__":
    main()
