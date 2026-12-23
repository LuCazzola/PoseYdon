#!/usr/bin/env python3
"""Publish the built site to another repository, one that is public and holds the site only. The
pages stay here, beside the code. Needs a `[publish]` table in parallax.toml; without it, this
script does nothing.

  publish.py                  build, check for leaks, copy, commit and push
  publish.py --check          build and check for leaks; push nothing
  publish.py --site <dir>     the same as either, with a site that is built already
  publish.py --setup          for GitHub Actions: a deploy key for the public repository, its private
                              half as this project's Actions secret, and GitHub Pages switched on
  publish.py --setup --local  only GitHub Pages: you push with your own login, and need no key

Setup does through `gh` what your login may do, after one yes, and prints the steps that are left.
A leak stops the copy. The check reads the built site, so it also sees what a tool wrote into it.
It finds what has a known shape and the words you forbid. It cannot tell that a sentence is
confidential: a person reads for that."""
import argparse
import fnmatch
import gzip
import html
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import tomllib
import zlib
from pathlib import Path

PARALLAX = Path(__file__).resolve().parents[1]
REPO = PARALLAX.parents[1]
SECRET = "PARALLAX_PUBLISH_KEY"  # the Actions secret, and the variable the workflow puts it in
KEY_TITLE = "parallax-docs"
BRANCH = "main"
AUTHOR = ("Docs", "noreply@parallax.invalid")  # `.invalid` belongs to nobody, so no account is shown
MESSAGE = "Update the site"                    # never a message or a hash of this repository
MARK = "This repository holds a built site. Each publish replaces every file in it.\n"  # in .nojekyll
STARTER = {"README.md", "LICENSE", "LICENSE.md", ".gitignore", "CNAME"}  # what a new repository may hold
SLUG = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9_.][\w.-]*")
# https://docs.github.com/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints
GITHUB_HOST_KEY = "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n"


def run(*command, **options):
    options = options if "input" in options else {"stdin": subprocess.DEVNULL, **options}
    try:
        return subprocess.run(command, capture_output=True, text=True, **options)
    except FileNotFoundError:
        return subprocess.CompletedProcess(command, 127, "", f"{command[0]} is not installed")


# ---- the settings -----------------------------------------------------------------------------

def load_config():
    try:
        whole = tomllib.loads((PARALLAX / "parallax.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(f"parallax.toml: cannot read it: {e}")
    cfg = whole.get("publish")
    if cfg is None:
        sys.exit("publish: parallax.toml has no [publish] table, so the site is not published elsewhere.\n"
                 "To turn it on, add:\n\n[publish]\nrepository = \"<docs organisation>/<project>\"")
    repository, words, known = cfg.get("repository"), cfg.get("forbidden", []), {"repository", "forbidden", "allow"}
    # A misspelled key would switch a protection off without a word, so it stops here.
    wrong = [f"unknown key `{key}` (known: {', '.join(sorted(known))})" for key in cfg if key not in known]
    if not isinstance(repository, str) or not repository.strip() or re.search(r"://[^/@]*:[^/@]*@", repository):
        wrong.append("`repository` must name the public repository, as \"owner/name\" and with no password")
    elif (slug_of(repository) or repository).lower() == (slug_of(origin()) or origin()).lower():
        wrong.append("`repository` is this project's own repository: name the one for the site")
    if not isinstance(words, list) or any(not isinstance(w, str) or len(w.strip()) < 3 for w in words):
        wrong.append("`forbidden` must be a list of words, each of three letters or more")
    for number, entry in enumerate(cfg.get("allow", []), 1):
        if not isinstance(entry, dict) or set(entry) - {"match", "file", "reason"} \
                or not all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("match", "reason")):
            wrong.append(f"allow entry {number}: it needs `match` (the exact text) and a `reason`; `file` is optional")
    if wrong:
        sys.exit("\n".join(f"parallax.toml: [publish] {w}" for w in wrong))
    return {**cfg, "source_roots": whole.get("source_roots", [])}


def origin():
    return run("git", "-C", str(REPO), "remote", "get-url", "origin").stdout.strip()


def slug_of(url):
    """`owner/name` of a GitHub address, or None."""
    found = re.search(r"github\.com[:/]+([^/\s]+/[^/\s]+?)(?:\.git)?/?$", url)
    return found.group(1) if found else (url if SLUG.fullmatch(url) else None)


def address(repository):
    owner, name = repository.lower().split("/")
    return f"https://{owner}.github.io/" + ("" if name == f"{owner}.github.io" else f"{repository.split('/')[1]}/")


# ---- the leak check ---------------------------------------------------------------------------

TEXT = {".html", ".htm", ".css", ".js", ".mjs", ".json", ".xml", ".txt", ".svg", ".webmanifest", ".csv", ".vtt"}
PACKED = {".gz", ".inv"}
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".ico", ".woff", ".woff2", ".ttf", ".otf", ".eot",
          ".mp4", ".webm", ".mp3", ".ogg", ".wav", ".wasm", ".pdf"}
NAMES = {"LICENSE", "CNAME", ".nojekyll"}  # site files with no extension
CODE = {".js", ".mjs", ".css"}             # where `a.local` is a property, not a host

KEY_FORMATS = re.compile("|".join((
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",                                       # AWS
    r"\bgh[pousr]_[A-Za-z0-9]{36,}|\bgithub_pat_[A-Za-z0-9_]{40,}",         # GitHub
    r"\bglpat-[\w-]{20,}",                                                  # GitLab
    r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}|hooks\.slack\.com/services/T[\w/]{20,}",  # Slack
    r"(?<![\w-])sk-(?=[A-Za-z_-]*\d)[A-Za-z0-9_-]{20,}",                    # Anthropic, OpenAI and others
    r"\b[sr]k_live_[A-Za-z0-9]{16,}|\bwhsec_[A-Za-z0-9]{24,}",              # Stripe
    r"\bAIza[\w-]{35}|\bGOCSPX-[\w-]{20,}|\bya29\.[\w-]{20,}",              # Google
    r"\bhf_[A-Za-z0-9]{30,}|\bnpm_[A-Za-z0-9]{36}|\bpypi-AgE[\w-]{40,}",    # Hugging Face, npm, PyPI
    r"\bSG\.[\w-]{20,}\.[\w-]{40,}|\bdop_v1_[0-9a-f]{64}",                  # SendGrid, DigitalOcean
    r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}",                          # a JSON web token
    r"\bAccountKey=[A-Za-z0-9+/=]{40,}")))                                  # Azure
PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|PuTTY-User-Key-File-\d")
URL_PASSWORD = re.compile(r"(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://[^\s/:@\"'<>`]*:[^\s/@\"'<>`]+@[\w.-]+", re.I)
EMAIL = re.compile(r"(?<![\w.+%-])[\w.+%-]+@(?:[\w-]+\.)+[A-Za-z][\w-]+")
HOME_PATH = re.compile(r"(?<![\w.~-])/(?:home|Users)/([A-Za-z0-9_][\w.-]*)|\b[A-Za-z]:\\{1,2}Users\\{1,2}([\w.-]+)")
OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PRIVATE_IP = re.compile(
    rf"(?<![\w.])(?:10\.{OCTET}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
    rf"\.{OCTET}\.{OCTET}(?!\w|\.\d)|(?<![\w:])(?:f[cd][0-9a-f]{{2}}|fe80):(?:[0-9a-f]{{0,4}}:){{1,6}}[0-9a-f]{{0,4}}", re.I)
INTERNAL_HOST = re.compile(
    r"(?<![\w.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:internal|local|localdomain|lan|corp|intranet|home\.arpa)"
    r"(?![\w(-]|\.\w)", re.I)
SOURCE_MAP = re.compile(r"sourceMappingURL=\s*data:[^\s*]*")
# Names that stand for "a name": the reserved domains of RFC 2606, and hosts every reader has.
NOT_AN_ADDRESS = re.compile(r"^git@|@(?:.*\.)?example\.(?:com|org|net)$|\.(?:example|invalid|test)$", re.I)
NOT_A_PERSON = {"user", "username", "you", "your-name", "yourname", "name", "runner"}
NOT_INTERNAL = ("host.docker.internal", "metadata.google.internal", "cluster.local")
SVG_PATH = re.compile(r"""\sd=("[^"]*"|'[^']*')""")  # `10.5.3.2` there is three numbers
TAG = re.compile(r"<[^<>]*>")
JSON_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))")
STRINGS = re.compile(rb"[\x20-\x7e]{8,}")


def masked(text):
    """Enough to find it on its line, never the whole."""
    return text[:min(8, len(text) // 3)] + "…"


def is_code_name(name, roots):
    """`package.module.Class.local` of this repository's own code: the first name is a package under
    a source root, and the second is in it or a later one is a class. `app.internal` stays a host."""
    first, second, *_ = labels = name.split(".")
    return any((REPO / root / first).is_dir() and (
        any((REPO / root / first / part).exists() for part in (second, f"{second}.py"))
        or any(re.fullmatch(r"[A-Z]\w*", label) for label in labels[1:-1])) for root in roots)


def rules(cfg, code):
    """(what it is, its pattern, which matches count) for each kind of leak."""
    def person(m):
        return (m.group(1) or m.group(2)).lower() not in NOT_A_PERSON

    def email(m):
        return not NOT_AN_ADDRESS.search(m.group(0)) and Path(m.group(0)).suffix.lower() not in TEXT | BINARY

    def host(m):
        name = m.group(0)
        return (not name.lower().endswith(NOT_INTERNAL) and not is_code_name(name, cfg["source_roots"])
                and (not code or m.string[:m.start()].endswith(("//", "@"))))

    def always(m):
        return True

    computer = re.compile(rf"(?:@|//)(?!localhost){re.escape(socket.gethostname())}(?![\w-])", re.I)
    own = [p for p in {str(REPO), str(Path.home())} if len(Path(p).parts) > 2]
    return [("a private key", PRIVATE_KEY, always), ("a key or token", KEY_FORMATS, always),
            ("a password in a URL", URL_PASSWORD, always), ("an e-mail address", EMAIL, email),
            ("a home path", HOME_PATH, person), ("a private IP address", PRIVATE_IP, always),
            ("an internal host name", INTERNAL_HOST, host), ("a source map", SOURCE_MAP, always),
            ("the name of this computer", computer, always),
            *(("a path of this computer", re.compile(re.escape(p) + r"(?![\w-])"), always) for p in own),
            # The message gives the word's number, so a log never holds it.
            *((f"forbidden word {n} of [publish]", re.compile(r"\s+".join(map(re.escape, word.split())), re.I), always)
              for n, word in enumerate(cfg.get("forbidden", []), 1))]


def views(text, suffix):
    """The text as it is written and as it is read: with no tags between the letters, and with
    HTML and JSON escapes resolved. Each has the same lines, so a finding names the right one."""
    def lines_only(match):
        return "\n" * match.group(0).count("\n")

    def resolved(match):
        return chr(int(match.group(1), 16)) if match.group(1) else " " if match.group(2) in "nrt" else match.group(2)

    text = SVG_PATH.sub(lines_only, text)
    read = JSON_ESCAPE.sub(resolved, text)
    # In JSON, `\n@name` is a new line and `@name`, so only the resolved text counts there.
    found = {read} if suffix == ".json" else {text, read}
    return found | {"\n".join(re.sub(r"[\r\n]", " ", html.unescape(line)) for line in shown.split("\n"))
                    for source in found for shown in (source, TAG.sub(lines_only, source))}


def content(path):
    """The text of a site file that a leak could sit in. Of a picture or a font, its readable runs."""
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    elif path.suffix == ".inv":  # Sphinx's inventory: four lines, then zlib
        *head, packed = data.split(b"\n", 4)
        data = b"\n".join([*head, zlib.decompress(packed)])
    if path.suffix.lower() in BINARY:
        return " ".join(found.decode() for found in STRINGS.findall(data))
    return data.decode("utf-8", errors="replace")


def find_leaks(site, cfg):
    """(file, line, what it is, the text) of each leak, in the order of the files."""
    found = []
    for path in sorted(p for p in site.rglob("*") if p.is_symlink() or not p.is_dir()):
        rel, suffix = path.relative_to(site).as_posix(), path.suffix.lower()
        active = rules(cfg, code=suffix in CODE)
        phrases = [(what, pattern) for what, pattern, _ in active if what.startswith("forbidden") and r"\s" in pattern.pattern]  # may wrap

        def search(line):
            return [(what, m.group(0)) for what, pattern, counts in active for m in pattern.finditer(line) if counts(m)]

        found += [(rel, 0, f"{what}, in the file's name", text) for what, text in search(rel)]
        whole = None
        if path.is_symlink():
            whole = "a link to another file"
        elif suffix == ".map":
            whole = "a source map"
        elif path.name not in NAMES and suffix not in TEXT | PACKED | BINARY:
            whole = "no site file"
        else:
            try:
                text = content(path)
            except (OSError, EOFError, ValueError, zlib.error):
                whole = "a packed file that the check cannot read"
        if whole:
            found.append((rel, 0, whole, rel))
            continue
        found += [(rel, *hit) for hit in sorted({(number, *hit) for view in views(text, suffix)
                                                 for number, line in enumerate(view.split("\n"), 1) for hit in search(line)}
                                              | {(view.count("\n", 0, m.start()) + 1, what, m.group(0)) for view in views(text, suffix)
                                                 for what, phrase in phrases for m in phrase.finditer(view)})]
    return found


def source_page(rel):
    """The page a built file came from, when there is one: that is the file to correct."""
    base = rel.removesuffix("index.html").rstrip("/")
    return next((f" (from docs/parallax/pages/{page})" for page in (f"{base}.md", f"{base}/index.md".lstrip("/"))
                 if rel.endswith("index.html") and (PARALLAX / "pages" / page).is_file()), "")


def warnings(site):
    """What a person should know and what stops nothing."""
    config = PARALLAX / "mkdocs.yml"
    found = re.search(r"^repo_url:\s*[\"']?([^\s\"']+)", config.read_text() if config.is_file() else "", re.M)
    slugs = {re.escape(s) for s in (slug_of(origin()), slug_of(found.group(1)) if found else None) if s}
    link = re.compile(rf"href=[\"']?https://github\.com/(?:{'|'.join(slugs)})(?![\w-])", re.I)
    pages = slugs and [p for p in site.rglob("*.html") if link.search(p.read_text(errors="replace"))]
    if pages:
        yield (f"{len(pages)} pages link to this project's own repository. When it is private, readers cannot open "
               "those links, and they show its name. The line `repo_url` of mkdocs.yml puts one on each page.")
    if pdfs := list(site.rglob("*.pdf")):
        yield f"{len(pdfs)} PDF files: the check does not see the text in them. Read them yourself."


def check(site, cfg):
    """Prints what the check found. True when nothing stops the copy."""
    if not (site / "index.html").is_file():
        print(f"publish: {site} holds no built site (no index.html)")
        return False
    entries, used, stopped = cfg.get("allow", []), set(), []
    for rel, line, what, text in find_leaks(site, cfg):
        number = next((n for n, e in enumerate(entries, 1)
                       if e["match"] == text and fnmatch.fnmatch(rel, e.get("file", "*"))), None)
        used.add(number)
        if number is None:
            stopped.append((f"{rel}:{line}" if line else rel) + f": {what}"
                           + (f": {masked(text)}" if text != rel else "") + source_page(rel))
    unused = [f"allow entry {n} of [publish] matches nothing now: take it out"
              for n in range(1, len(entries) + 1) if n not in used]
    print("\n".join([f"warning: {text}" for text in [*warnings(site), *unused]] + stopped + [
        f"publish: {len(stopped)} leaks. Nothing is copied. Correct the page and build again. When one is meant "
        "to be public, add it under [[publish.allow]] in parallax.toml, with `match` and `reason`."
        if stopped else "leak check passed"]))
    return not stopped


# ---- the copy ---------------------------------------------------------------------------------

def private_folder():
    """A folder only this user can read; in memory when the system has that, so a key meets no disk."""
    memory = "/dev/shm"
    return tempfile.TemporaryDirectory(prefix="parallax-", dir=memory if os.access(memory, os.W_OK) else None)


class Target:
    """The public repository, through a working copy that lives as long as the push."""

    def __init__(self, repository, folder, key=""):
        self.work, self.name = Path(folder, "work"), repository
        self.work.mkdir()
        # A hook of this repository may have started us: its GIT_DIR must not reach the other one.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k.startswith(("GIT_SSH", "GIT_ASKPASS"))}
        self.env.update(TZ="UTC", GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
                        GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1])
        url = repository
        if SLUG.fullmatch(repository):  # with no key, the way this person signs in already
            https = origin().startswith("https://") and not key
            url = f"https://github.com/{repository}.git" if https else f"git@github.com:{repository}.git"
        if key:
            key_file, hosts = Path(folder, "publish_key"), Path(folder, "known_hosts")
            key_file.touch(mode=0o600)
            key_file.write_text(key.strip() + "\n")  # `gh secret set` drops the last newline; ssh needs it
            hosts.write_text(GITHUB_HOST_KEY)
            self.env["GIT_SSH_COMMAND"] = (f"ssh -F /dev/null -i {key_file} -o IdentitiesOnly=yes -o BatchMode=yes "
                                           f"-o StrictHostKeyChecking=yes -o UserKnownHostsFile={hosts}")
        self.git("init", "-q", "-b", BRANCH)
        self.git("remote", "add", "origin", url)

    def git(self, *args, may_fail=False):
        """Git with nothing of this person in the commit: no hooks and no signature."""
        quiet = [x for pair in ("core.hooksPath=/dev/null", "commit.gpgSign=false", "push.gpgSign=false",
                                "core.attributesFile=/dev/null", "core.autocrlf=false", "push.followTags=false")
                 for x in ("-c", pair)]
        out = run("git", *quiet, *args, cwd=self.work, env=self.env)
        if out.returncode and not may_fail:
            sys.exit(f"publish: `git {args[0]}` failed for {self.name}:\n{out.stderr.strip()}")
        return out

    def fetch(self):
        """The site as it is published now; False when the repository is empty. Refuses one that holds
        something else: a wrong name in parallax.toml must not replace another project."""
        heads = [line.split("refs/heads/")[1] for line in self.git("ls-remote", "--heads", "origin").stdout.splitlines()]
        if not heads:
            return False
        if BRANCH not in heads:
            sys.exit(f"publish: {self.name} has no branch `{BRANCH}`, but it has others: is it the right repository?")
        self.git("fetch", "-q", "--depth", "1", "origin", BRANCH)
        self.git("reset", "-q", "--hard", "FETCH_HEAD")
        files = set(self.git("ls-files", "-z").stdout.split("\0")) - {""}
        mark = self.work / ".nojekyll"
        if files - STARTER and not (mark.is_file() and not mark.is_symlink() and mark.read_text() == MARK):
            sys.exit(f"publish: {self.name} holds files that parallax did not put there, and a publish replaces every file. "
                     "Name an empty repository in [publish].")
        return True

    def push(self, site=None):
        """The built site and nothing else. A CNAME stays: GitHub Pages writes it for your own domain.
        False when the repository has it already."""
        for path in self.work.iterdir():
            if path.name not in (".git", "CNAME"):
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        if site:
            shutil.copytree(site, self.work, dirs_exist_ok=True)
        (self.work / ".nojekyll").write_text(MARK)
        self.git("add", "-A", "-f")
        if not self.git("diff", "--cached", "--quiet", may_fail=True).returncode:
            return False
        self.git("commit", "-q", "-m", MESSAGE)
        self.git("push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}")
        return True


def publish(cfg, site, only_check, key):
    repository = cfg["repository"]
    with private_folder() as folder:
        if site is None:
            site = Path(folder, "site")
            for script, *args in (["check_docs.py"], ["serve.py", "--build", "-d", str(site)]):
                if subprocess.run([sys.executable, str(PARALLAX / "tools" / script), *args], cwd=REPO).returncode:
                    sys.exit(f"publish: {script} failed, so nothing is copied")
        if not check(site, cfg):
            return 1
        if only_check:
            return 0
        if os.environ.get("GITHUB_ACTIONS") and SLUG.fullmatch(repository) and not key:
            sys.exit(f"publish: the secret {SECRET} is empty. Run `python3 docs/parallax/tools/publish.py --setup` once.")
        target = Target(repository, folder, key)
        target.fetch()
        print(f"published to {repository}" if target.push(site) else f"{repository} is up to date: nothing to push")
    if slug_of(repository):
        print(address(slug_of(repository)))
    return 0


# ---- setup ------------------------------------------------------------------------------------

def gh(*args, **options):
    return run("gh", *args, **options)


def keys_disabled(owner):
    return (f"publish: the organisation {owner} blocks deploy keys, so no key is stored. An owner of it can allow them: "
            f"Settings, Member privileges, Deploy keys.\n  https://github.com/organizations/{owner}/settings/member_privileges\n"
            "Then run --setup again. Or publish from your own computer, which needs no key: --setup --local.")


def give_key(repository, project, folder):
    """A new deploy key in place of the last one. Its private half goes to the project's Actions
    secret, through standard input, and nowhere else."""
    path, keys = Path(folder, "key"), f"repos/{repository}/keys"
    # -C: without it, the comment holds the name of this person and this computer.
    if run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", KEY_TITLE, "-f", str(path)).returncode:
        sys.exit("publish: ssh-keygen failed; no key is stored")
    old = gh("api", keys, "--jq", f'.[] | select(.title == "{KEY_TITLE}") | .id').stdout.split()
    added = gh("api", keys, "-f", f"title={KEY_TITLE}", "-f", f"key={path.with_suffix('.pub').read_text().strip()}",
               "-F", "read_only=false", "--jq", ".id")
    said = added.stdout + added.stderr
    if added.returncode:
        sys.exit(keys_disabled(repository.split("/")[0]) if "disabled" in said.lower() else
                 f"publish: GitHub did not take the deploy key, and no key is stored:\n{said.strip()}")
    stored = gh("secret", "set", SECRET, "--repo", project, input=path.read_text())
    # The key that no secret matches goes: the new one when the secret failed, else the ones before.
    for number in [added.stdout.strip()] if stored.returncode else old:
        gh("api", "-X", "DELETE", f"{keys}/{number}")
    if stored.returncode:
        sys.exit(f"publish: `gh secret set` failed for {project}, and the key is deleted:\n{stored.stderr.strip()}")
    print(f"The private key is in the Actions secret {SECRET} of {project}, and nowhere else.")


def setup(cfg, local):
    repository, project = cfg["repository"], slug_of(origin())
    if not SLUG.fullmatch(repository):
        sys.exit("publish: --setup knows GitHub only: `repository` must be \"owner/name\"")
    owner, name = repository.split("/")
    create = f"Create the public repository, with no file in it:\n   https://github.com/new?owner={owner}&name={name}&visibility=public"
    seen = gh("api", f"repos/{repository}", "--jq", ".permissions.admin")
    admin, pages = seen.stdout.strip() == "true", False
    if "HTTP 404" in seen.stderr:
        sys.exit(f"{create}\nThen run --setup again: it does the rest. Nothing is made yet.")
    if not local:
        if not (project and admin and shutil.which("ssh-keygen")):
            sys.exit(f"publish: --setup needs `ssh-keygen`, a GitHub remote `origin`, and a `gh` login that is an admin of {repository}. "
                     "No key is made. Without GitHub Actions, use --setup --local.")
        if gh("api", f"orgs/{owner}", "--jq", ".deploy_keys_enabled_for_repositories").stdout.strip() == "false":
            sys.exit(keys_disabled(owner))
    if admin:
        print(f"This changes {repository} on GitHub: Pages goes on, from the branch {BRANCH}"
              + ("." if local else f", and a new deploy key replaces the one named {KEY_TITLE}.\n"
                 f"It also sets the Actions secret {SECRET} of {project}."))
        try:
            answer = input("Go on? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            sys.exit("publish: nothing is changed")
        with private_folder() as folder:
            target = Target(repository, folder)
            if not target.fetch():
                target.push()  # Pages needs a branch
            on = gh("api", f"repos/{repository}/pages", "-f", f"source[branch]={BRANCH}", "-f", "source[path]=/")
            pages = not on.returncode or "HTTP 409" in on.stderr  # 409: it is on already
            if not local:
                give_key(repository, project, folder)
    steps = [create] if seen.returncode else []
    steps.append("Publish once from here: python3 docs/parallax/tools/publish.py"
                 + ("" if local else "\n   Or commit .github/workflows/docs-publish.yml and start it from the Actions tab."))
    if not pages:
        steps.append(f"Switch the site on: https://github.com/{repository}/settings/pages\n"
                     f"   Source: \"Deploy from a branch\". Branch: {BRANCH}, folder: / (root).")
    steps.append(f"Open {address(repository)}")
    print("\n".join(["Left to do:", *(f"{number}. {step}" for number, step in enumerate(steps, 1))]))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--check", "--setup", "--local"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--site", type=Path, metavar="DIR")
    args = parser.parse_args()
    key = os.environ.pop(SECRET, "")  # before anything else starts, so no other program gets it
    cfg = load_config()
    if args.setup:
        return setup(cfg, args.local)
    return publish(cfg, args.site and args.site.resolve(), args.check, key)


if __name__ == "__main__":
    sys.exit(main())
