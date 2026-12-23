#!/usr/bin/env python3
"""pulsar guard: a PreToolUse hook.

In an agent session (the runner sets PULSAR_CAN) each case below is refused (exit 2).

A session a person started works as it does in a repository without pulsar: the guard lets
every case below pass, and asks nothing. `pulsar set questions on` turns two questions on, on
that computer alone: before an edit of one of pulsar's own files (the list PROTECTED), and
before `pulsar approve`. Then a session that shows no permission question
(`bypassPermissions`) is refused those two.

The cases:
  1. editing a protected file with a file-editing tool. Protected files are
     pulsar's own (below), the sibling plugins' tools and settings (SIBLINGS, for agent
     sessions only), plus `[protect] paths` in `.skills/pulsar/config.toml`, read as it is
     on the default branch so a session cannot shorten the list. In an agent session also
     any file outside the working copy, but the temp folder. The runner denies the Bash
     sandbox writes to the same files, so a command cannot change them either
  2. `git push`: a session's token writes no code. `pulsar push` hands the branch to the
     runner, which checks its name, its owner and its protected files, and pushes it
  3. any other write of code, of a pull request or of a commit status with `gh`: the runner does
     it, after `pulsar pull`, `verdict`, `merge` or `drop`. And the deletion of a local branch
     that is not an agent's work branch, `agents/pulsar/<agent>/<name>`
  4. every milestone write and all
     branch-protection writes are for the human
  5. in an agent session, any connector (MCP) tool call: a connector acts outside
     every rule here
  6. in an agent session, a command that names `api.github.com`, `GH_TOKEN`,
     `GITHUB_TOKEN`, `GH_CONFIG_DIR` or a git `credential`, or runs `gh auth` to read,
     change or add a login: GitHub is reached through `gh` and
     `git`, never with the token directly
  7. `pulsar approve`, which posts the owner's approval of a pull request

The runner sets PULSAR_CAN (code | review | plan) for agent sessions; it is
unset in interactive sessions. PULSAR_HUMAN=1 in the environment that Claude
Code starts in skips the two questions too. The guard reads the text of a command, so it
catches drift, not intent. It leaves out text that does not run: a here-document that goes to a
file, a message, a search pattern. What it cannot tell, it takes as a command that runs. The hard boundaries are branch protection on GitHub, the
agents' own GitHub App with a token per session and role,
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
# `mkdocs.yml`: agents add each new page to its nav. And what a coding agent loads as instructions
# by itself, in any folder: the reviewer would follow a file of the change that it judges.
SIBLINGS = (
    ".skills/azimuth/azimuth.toml",
    ".skills/azimuth/RULES.md",
    ".skills/azimuth/tools/",
    ".skills/azimuth/tickets/README.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "AGENTS.md",
    ".githooks/",
    ".claude/",  # hooks, skills and agents: what the next session starts or follows
    ".mcp.json",
    "docs/parallax/parallax.toml",
    "docs/parallax/tools/",
    "docs/parallax/requirements.txt",
)
WRITE_METHOD = re.compile(r"(?:-X|--method)[\s=]*(POST|PUT|PATCH|DELETE)\b", re.I)
READ_METHOD = re.compile(r"(?:-X|--method)[\s=]*GET\b", re.I)
FIELD_FLAG = re.compile(r"(?:^|\s)(?:-f|-F|--field|--raw-field|--input)(?:\s|=)")


def from_top(path, place):
    """Whether a changed file touches `place`: it is that file or folder, it is in it, or it stands where
    a folder above it was, as a link does. Without the case, because some disks do not tell it apart."""
    path, place = path.casefold(), place.casefold().rstrip("/")
    return path == place or path.startswith(place + "/") or place.startswith(path + "/")


def matches(path, pattern):
    """A name with no `/` is that file at any depth; a single name ending in `/` is that
    folder at any depth; anything else is one path, or one folder, from the top."""
    if "/" not in pattern:
        return path.casefold().split("/")[-1] == pattern.casefold()
    if pattern.endswith("/") and "/" not in pattern[:-1]:
        return pattern[:-1].casefold() in path.casefold().split("/")
    return from_top(path, pattern)


def project_config(root):
    """config.toml as it is on the default branch, so a session cannot change what binds it;
    the working copy's when the default branch has none."""
    try:
        import tomllib
    except ImportError:
        return {}
    text = git(root, "show", f"refs/remotes/origin/{default_branch(root)}:.skills/pulsar/config.toml")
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
    """`[protect] paths`: the files only the human changes, on top of pulsar's own. An agent session could
    move `origin/<default>` in its own clone, so there the runner's note beside the copy has the list."""
    note = os.environ.get("PULSAR_SESSION")
    if note and os.environ.get("PULSAR_CAN"):
        try:
            with open(note) as handle:
                return strings(json.load(handle)["protect"])
        except (OSError, ValueError, KeyError, TypeError):
            pass  # a runner from before 0.3.17 wrote no list
    return strings(project_config(root).get("protect", {}).get("paths", []))


# --- which part of a command runs ---------------------------------------------------------------
#
# A command can hold text that never runs: a here-document that `cat` writes to a file, a commit
# message, a pattern for grep. The checks below read only what runs. What this cannot read, it
# hands over whole, so a doubt still refuses or asks.

SHELLS = {"sh", "bash", "dash", "zsh", "ksh", "ash", "fish"}
RUNNERS = {"eval", "ssh", "su", "xargs", "parallel", "watch"}  # they run their arguments or their input
PRINTS = {"echo", "printf", "cat", "tee", "grep", "egrep", "fgrep", "rg", "head", "tail", "sort", "uniq", "wc", "tr", "cut", "diff",
          "cmp", "ls", "stat", "jq", "less", "nl", "mkdir", "touch", "rm", "cp", "mv", "ln", "chmod", "cd", "pwd", "true", "false",
          "test", "[", "[[", "sleep", "date"}  # they run neither
LEADS = {"command", "time", "nohup", "exec", "builtin", "setsid", "if", "then", "elif", "else", "while", "until", "do", "!", "{"}
CODE = re.compile(r"(python|perl|ruby|node|php)[\d.]*")
STARTS_PROGRAMS = re.compile(r"system|subprocess|popen|exec|spawn|`|Kernel|%x", re.I)
ASSIGN = re.compile(r"\w+\+?=")
APPROVE = re.compile(r"(\bpulsar|\$\S*)[\"']?\s+[\"']?approve\b")


class Unsure(Exception):
    """The command has a form that this does not read."""


class Part:
    """One simple command: its words without their quotes, and the text it gets as input."""
    def __init__(self):
        self.words, self.input, self.writes, self.grouped = [], [], [], False


def quoted_end(text, at):
    """The index after the quoted text that starts at `at`."""
    mark, at = text[at], at + 1
    while at < len(text) and text[at] != mark:
        if mark == '"' and text.startswith("$(", at):
            at = paren_end(text, at + 1)
            continue
        at += 2 if text[at] == "\\" and mark != "'" else 1
    if at >= len(text):
        raise Unsure
    return at + 1


def heredoc_end(text, at, name, tabs):
    """(body, index after its last line) of the here-document whose body starts at `at`."""
    lines = []
    while at < len(text):
        end = text.find("\n", at)
        end = len(text) if end < 0 else end
        line = text[at:end]
        at = end + 1
        if (line.lstrip("\t") if tabs else line) == name:
            return "\n".join(lines), min(at, len(text))
        lines.append(line)
    return "\n".join(lines), len(text)


def paren_end(text, at):
    """The index after the `)` that closes the `(` at `at`."""
    depth, waiting = 0, []
    while at < len(text):
        c = text[at]
        if c == "\\":
            at += 2
            continue
        if c in "'\"`":
            at = quoted_end(text, at)
            continue
        found = re.match(r"<<(-?)[ \t]*(['\"]?)([\w.-]+)\2", text[at:]) if text.startswith("<<", at) and not text.startswith("<<<", at) else None
        if found:
            waiting.append((found.group(3), bool(found.group(1))))
            at += found.end()
            continue
        if text.startswith("<<<", at):
            at += 3
            continue
        at += 1
        if c == "\n":
            for name, tabs in waiting:
                _, at = heredoc_end(text, at, name, tabs)
            waiting = []
        depth += (c == "(") - (c == ")")
        if depth == 0 and c == ")":
            return at
    raise Unsure


def inner_commands(text):
    """The commands in `$(...)` and backquotes of a text that the shell expands."""
    found, at = [], 0
    while at < len(text):
        if text[at] == "\\":
            at += 2
        elif text.startswith("$(", at):
            end = paren_end(text, at + 1)
            found.append(text[at + 2:end - 1])
            at = end
        elif text[at] == "`":
            end = quoted_end(text, at)
            found.append(text[at + 1:end - 1])
            at = end
        else:
            at += 1
    return found


def pipelines(text):
    """([[Part, ...] for each pipeline], [the commands inside it that run first])."""
    lines, inner, part, line = [], [], Part(), []
    word, quoted, want, waiting, at = None, False, "", [], 0

    def end_word():
        nonlocal word, quoted, want
        if word is None:
            return
        if want == "<<<":
            part.input.append(word)
        elif want.startswith("<<"):
            waiting.append((part, word, want == "<<-", quoted))
        elif want.startswith(">"):
            part.writes.append(word)
        elif not want:
            part.words.append(word)
        word, quoted, want = None, False, ""

    def end_part(piped=False):
        nonlocal part, line
        end_word()
        part.grouped = piped and (not part.words or part.words[0] in ("}", "done", "fi", "esac"))
        if part.words or part.input or part.grouped:
            line.append(part)
        part = Part()
        if not piped and line:
            lines.append(line)
            line = []

    while at < len(text):
        c = text[at]
        if c == "\\":
            if text[at + 1:at + 2] != "\n":
                word, quoted = (word or "") + text[at + 1:at + 2], True
            at += 2
        elif c == "'":
            end = quoted_end(text, at)
            if word is not None and word.endswith("$") and "\\" in text[at:end]:
                raise Unsure  # $'...' can spell any text
            word, quoted, at = (word or "") + text[at + 1:end - 1], True, end
        elif c == '"':
            end = quoted_end(text, at)
            inside = text[at + 1:end - 1]
            inner += inner_commands(inside)
            word, quoted, at = (word or "") + re.sub(r'\\(["\\$`])', r"\1", inside), True, end
        elif text.startswith("$(", at):
            end = paren_end(text, at + 1)
            inner.append(text[at + 2:end - 1])
            word, at = (word or "") + "$()", end
        elif c == "`":
            end = quoted_end(text, at)
            inner.append(text[at + 1:end - 1])
            word, at = (word or "") + "$()", end
        elif c in "<>" and text[at + 1:at + 2] == "(":
            raise Unsure  # one command reads the output of another as a file
        elif c in "<>":
            if word is not None and word.isdigit():
                word = None
            end_word()
            want = next(o for o in ("<<<", "<<-", "<<", ">>", ">|", ">&", "<&", "<>", "<", ">") if text.startswith(o, at))
            at += len(want)
            want = "<" if want in (">&", "<&", "<>") else want
        elif c == "#" and word is None:
            end = text.find("\n", at)
            at = len(text) if end < 0 else end
        elif c == "\n":
            end_part()
            at += 1
            for owner, name, tabs, plain in waiting:
                body, at = heredoc_end(text, at, name, tabs)
                owner.input.append(body)
                inner += [] if plain else inner_commands(body)
            waiting = []
        elif c == "&" and text[at + 1:at + 2] == ">":
            end_word()
            at += 1
        elif c == "|" and text[at + 1:at + 2] != "|":
            end_part(piped=True)
            at += 2 if text[at + 1:at + 2] == "&" else 1
        elif c in ";&|()":
            end_part()
            at += 1
            if c == ")" and re.match(r"[ \t]*\|(?!\|)", text[at:]):
                part.grouped = True  # its output goes on into the pipe
        elif c in " \t":
            end_word()
            at += 1
        else:
            word, at = (word or "") + c, at + 1
    end_part()
    return lines, inner


def program(words):
    """(name of the program, its arguments); the name is "" when it cannot be told."""
    words = list(words)
    while words and (ASSIGN.match(words[0]) or words[0] in LEADS or words[:2] == ["uv", "run"]):
        words = words[2:] if words[0] == "uv" else words[1:]
    if words and words[0] == "timeout" and len(words) > 2 and re.fullmatch(r"[\d.]+[smhd]?", words[1]):
        return program(words[2:])
    if not words or words[0].startswith(("-", "$")):
        return "", words
    return words[0].split("/")[-1], words[1:]


def subcommand(args, with_value):
    """The arguments from the subcommand on, without the options before it."""
    args = list(args)
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] in with_value else args[1:]
    return args


def without_texts(args):
    """gh's arguments with every message, title and body taken out: they are text for a reader."""
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg in ("-b", "--body", "-t", "--title", "--subject", "--notes"):
            skip = True
            continue
        out.append(re.sub(r"(?s)^(body|title|description)=.*", r"\1=", arg))
    return out


def running(text, depth=0):
    """The commands of `text` that run or may run, as [(name of the program, text)]. Raises Unsure."""
    if depth > 5:
        raise Unsure
    lines, inner = pipelines(text)
    out = [found for command in inner for found in running(command, depth + 1)]
    parts = [part for line in lines for part in line]
    called = [program(part.words) for part in parts]
    by_name = [(name, args) for name, args in called if name in SHELLS | {"source", ".", "chmod", ""} or CODE.fullmatch(name)]
    by_name += [(part.words[0].split("/")[-1], []) for part in parts if part.words and "/" in part.words[0]]

    def used_later(written):
        """Whether a file that this command writes may be run by it too."""
        names = {w.split("/")[-1] for w in written}
        return bool(names) and any(name in names or any(a.split("/")[-1] in names for a in args) for name, args in by_name)

    for line in lines:
        reach = False  # whether what stands before a pipe may be run after it
        for part in reversed(line):
            name, args = program(part.words)
            data = [*args, *part.input]
            joined = " ".join(part.words)
            if part.grouped and reach:
                raise Unsure
            if name in SHELLS:
                inline = next((i for i, a in enumerate(args) if re.fullmatch(r"-[a-zA-Z]*c", a)), None)
                script = [a for a in args if not a.startswith("-") and not a.startswith("/dev/")]
                if inline is not None:
                    out += running(" ".join(args[inline + 1:inline + 2]), depth + 1)
                    out.append(("", " ".join(args[inline + 2:])))
                hungry = inline is not None or not script or "-s" in args
                out += [found for body in part.input if hungry for found in running(body, depth + 1)]
                reach = hungry
            elif name in RUNNERS:
                out += running(" ".join(args), depth + 1) + [("", " ".join(args))]
                out += [found for body in part.input for found in running(body, depth + 1)]
                reach = True
            elif CODE.fullmatch(name):
                inline = next((i for i, a in enumerate(args) if a in ("-c", "-e", "-r")), None)
                script = [a for a in args if not a.startswith("-")]
                code = args[inline + 1:inline + 2] if inline is not None else [] if script else part.input
                out += [("", re.sub(r"[\"',\[\]()\s]+", " ", c)) for c in code if STARTS_PROGRAMS.search(c)]
                if inline is None and script:  # `python3 .../pulsar <arguments>`
                    out += running_words(args[args.index(script[0]):])
                reach = inline is None and not script
            elif name in PRINTS or name == "find" and not any(a.startswith(("-exec", "-ok")) for a in args) \
                    or name == "sed" and args[:1] == ["-n"] and re.fullmatch(r"[^;{}\n]*p", " ".join(args[1:2])):
                if reach or used_later(part.writes + (args if name == "tee" else [])):
                    out += [("", d) for d in data] + [("", " ".join(args))]
                    out += [found for d in [*data, " ".join(args)] for found in running(d, depth + 1)]
                reach = reach and name in ("cat", "tee", "head", "tail", "grep", "egrep", "fgrep", "rg", "sort", "uniq", "tr", "cut", "nl", "jq")
            elif name in ("git", "gh", "pulsar"):
                out += running_words([name, *args])
                reach = False
            elif not name and all(ASSIGN.match(w) for w in part.words):
                if any(p.words and any(w.startswith("$") for w in p.words[:1]) for p in parts):
                    out.append(("", joined.split("=", 1)[-1]))  # a variable that is run as a command
            else:
                out += [("", joined)] + [("", body) for body in part.input]
                reach = True
    return out


def running_words(words):
    """A call of git, gh or pulsar without the text it carries; any other program as it is."""
    name, args = words[0].split("/")[-1], words[1:]
    if name == "pulsar":
        return [("pulsar", " ".join(["pulsar", *subcommand(args, ())[:1]]))]
    if name == "git":
        rest = subcommand(args, ("-C", "-c", "--git-dir", "--work-tree", "--namespace"))
        before = args[:len(args) - len(rest)]
        if any("alias." in a for a in before) or rest[:1] == ["config"] or {"--exec", "-x", "foreach", "run"} & set(rest[:4]):
            return [("", " ".join(words))]
        return [("git", " ".join(["git", *before, *rest]))] if rest[:1] in (["push"], ["branch"]) else []
    if name == "gh":
        rest = subcommand(args, ("-R", "--repo"))
        if rest[:1] == ["api"] or rest[:2] == ["pr", "merge"]:
            return [("gh", " ".join(["gh", *without_texts(rest)]))]
        return [("", " ".join(words))] if rest[:1] in (["alias"], ["extension"]) else []
    return [("", " ".join(words))]


def commands_of(command):
    """What of a Bash command runs. What cannot be read is taken as it stands, text included."""
    try:
        return running(command)
    except (Unsure, IndexError, RecursionError):
        return [("", command)]


def approves(command):
    return any(name not in ("git", "gh") and APPROVE.search(text) for name, text in commands_of(command))


def is_protected(root, rel_path, agent=True):
    rel_path = rel_path.replace(os.sep, "/")
    own = any(from_top(rel_path, p) or matches(rel_path, p) for p in PROTECTED + (SIBLINGS if agent else ()))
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
    return git(root, "symbolic-ref", "refs/remotes/origin/HEAD").removeprefix("refs/remotes/origin/") or "main"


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
        if any(from_top(rel, p) for p in PROTECTED):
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


def check_push(whole):
    for name, command in commands_of(whole):
        if name in ("", "git") and re.search(r"\bgit\b[^|;&]*\bpush\b", command):
            block("a session puts no code on GitHub by itself. Commit, then run `pulsar push`: the runner checks the branch and pushes it.")


def check_github(command, can):
    if approves(command):
        block("`pulsar approve` is the owner's command; an agent session does not approve.")
    # A call of `gh` that was read word by word is one command: a `|` in it stands in quotes, as in `--jq '.a | .b'`.
    for part in [part for name, text in commands_of(command) for part in ([text] if name == "gh" else re.split(r"[|;&\n]+", text))]:
        if re.search(r"\bgit\s+branch\s+(-\S*[dD]\S*|--delete)\b", part):
            names = [a for a in part.split("branch", 1)[1].split() if not a.startswith("-")]
            if any(not work_branch(n) for n in names):
                block("agents delete only their work branches, agents/pulsar/<agent>/<name>.")
        writes = re.search(r"\bgh\s+api\b", part) and (WRITE_METHOD.search(part) or FIELD_FLAG.search(part) and not READ_METHOD.search(part))
        if re.search(r"\bgh\s+pr\s+merge\b", part) or writes and re.search(r"/(git|pulls|statuses|merges|contents)\b", part):
            block("a session writes no code, pull request or commit status on GitHub by itself: the runner does it, after `pulsar pull`, "
                  "`pulsar verdict`, `pulsar merge` or `pulsar drop`.")
        if writes and re.search(r"/protection\b|/rulesets\b", part):
            block("branch protection is changed by the human only.")
        if writes and re.search(r"/milestones\b", part):
            block("milestones belong to the human. A finished one stays open: say in your report that it is met, and go to the next one.")


def questions_on():
    """Whether this computer's owner wants the two questions: `pulsar set questions on` makes the
    file. It is in the runner's state, where no agent session writes, and binds no agent session."""
    return os.path.exists(os.path.join(os.environ.get("PULSAR_HOME") or os.path.expanduser("~/.local/share/pulsar"), "questions"))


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
    if not can and not questions_on():
        return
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
            if approves(command):
                block("`pulsar approve` posts the owner's approval of a pull request, with no review.")
            return
        check_push(command)
        check_github(command, can)
        check_raw_api(command, can)
    else:
        check_edit(root, tool_input, can)


def without_words(command, depth=0):
    """A command without the text that it only carries: a pattern to search for, a commit message, the text of
    a comment. What cannot be read is taken whole."""
    if depth > 5:
        return command
    try:
        lines, inner = pipelines(command)
    except (Unsure, IndexError):
        return command
    out = [without_words(one, depth + 1) for one in inner]
    for part in (part for line in lines for part in line):
        name, args = program(part.words)
        if name in ("grep", "egrep", "fgrep", "rg") or name == "pulsar":
            args = []
        elif name == "gh" or name == "git" and {"commit", "tag", "notes", "merge"} & set(args[:4]):
            args = [a for i, a in enumerate(without_texts(args)) if not re.match(r"-\w*m|--message", a) and not re.fullmatch(r"-\w*m|--message", args[i - 1] if i else "")] \
                if name == "git" else without_texts(args)
        out.append(" ".join([*[w for w in part.words if ASSIGN.match(w)], name, *args, *part.input]))
    return "\n".join(out)


def check_raw_api(command, can):
    """The rules above read `gh` and `git` commands. An agent that reached GitHub's API another
    way (curl, a script) would pass them, so an agent session reaches it only through `gh`."""
    if can and re.search(r"api\.github\.com|GH_TOKEN|GITHUB_TOKEN|GH_CONFIG_DIR|\bgh\s+auth\s+(token|login|refresh|switch|setup-git)\b"
                         r"|\bgit\b[^\n]*\scredential(-\w+)?\b|\bgit-credential|\bcredential\.", without_words(command)):
        block("agent sessions reach GitHub only through gh and git, never with the token directly.")


if __name__ == "__main__":
    main()
