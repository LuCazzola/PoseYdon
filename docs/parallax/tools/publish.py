#!/usr/bin/env python3
"""Publish the built site to another repository, one that is public and holds the site only. The
pages stay here, beside the code. Needs a `[publish]` table in parallax.toml; without it, this
script does nothing.

  publish.py                  build, check for leaks, copy, commit and push
  publish.py --check          build and check for leaks; push nothing
  publish.py --site <dir>     the same as either, with a site that is built already
  publish.py --setup          for GitHub Actions: make a deploy key, store it as this project's
                              Actions secret, and print the steps that are left
  publish.py --setup --local  print the steps for a push from your own computer; make no key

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
TOOLS = PARALLAX / "tools"
SECRET = "PARALLAX_PUBLISH_KEY"  # the Actions secret, and the variable the workflow puts it in
BRANCH = "main"
AUTHOR = ("Docs", "noreply@parallax.invalid")  # `.invalid` belongs to nobody, so no account is shown
MESSAGE = "Update the site"                    # never a message or a hash of this repository
MARK = "This repository holds a built site. Each publish replaces every file in it.\n"  # in .nojekyll
STARTER = {"README.md", "LICENSE", "LICENSE.md", ".gitignore", "CNAME"}  # what a new repository may hold
KEYS = {"repository", "forbidden", "allow"}
SLUG = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9_.][\w.-]*")
# https://docs.github.com/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints
GITHUB_HOST_KEY = "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n"


# ---- the settings -----------------------------------------------------------------------------

def load_config():
    try:
        with (PARALLAX / "parallax.toml").open("rb") as f:
            cfg = tomllib.load(f).get("publish")
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(f"parallax.toml: cannot read it: {e}")
    if cfg is None:
        sys.exit("publish: parallax.toml has no [publish] table, so the site is not published elsewhere.\n"
                 "To turn it on, add:\n\n[publish]\nrepository = \"<docs organisation>/<project>\"")
    # A misspelled key would switch a protection off without a word, so it stops here.
    wrong = [f"unknown key `{key}` (known: {', '.join(sorted(KEYS))})" for key in cfg if key not in KEYS]
    repository = cfg.get("repository")
    if not isinstance(repository, str) or not repository.strip():
        wrong.append("`repository` must name the public repository, as \"owner/name\"")
    elif re.search(r"://[^/@]*:[^/@]*@", repository):
        wrong.append("`repository` holds a password: write \"owner/name\"")
    elif same_repository(repository, origin()):
        wrong.append("`repository` is this project's own repository: name the one for the site")
    words = cfg.get("forbidden", [])
    if not isinstance(words, list) or any(not isinstance(w, str) or len(w.strip()) < 3 for w in words):
        wrong.append("`forbidden` must be a list of words, each of three letters or more")
    for number, entry in enumerate(cfg.get("allow", []), 1):
        if not isinstance(entry, dict) or set(entry) - {"match", "file", "reason"}:
            wrong.append(f"allow entry {number}: it has `match`, `reason` and, if you want, `file`")
        elif not all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("match", "reason")):
            wrong.append(f"allow entry {number}: it needs `match` (the exact text) and a `reason`")
    if wrong:
        sys.exit("\n".join(f"parallax.toml: [publish] {w}" for w in wrong))
    return cfg


def origin():
    return subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                          capture_output=True, text=True).stdout.strip()


def slug_of(url):
    """`owner/name` of a GitHub address, or None."""
    found = re.search(r"github\.com[:/]+([^/\s]+/[^/\s]+?)(?:\.git)?/?$", url)
    return found.group(1) if found else (url if SLUG.fullmatch(url) else None)


def same_repository(a, b):
    a, b = (slug_of(x) or x.rstrip("/").removesuffix(".git") for x in (a, b))
    return a.lower() == b.lower()


def address(repository):
    slug = slug_of(repository)
    if not slug:
        return None
    owner, name = slug.split("/")
    host = f"{owner.lower()}.github.io"
    return f"https://{host}/" if name.lower() == host else f"https://{host}/{name}/"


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


def own_paths():
    return [p for p in {str(REPO), str(Path.home())} if len(Path(p).parts) > 2]


def rules(words, code=False):
    """(what it is, function from a line to the texts found) for each kind of leak."""
    def every(pattern, unless=lambda text: False):
        return lambda line: [m.group(0) for m in pattern.finditer(line) if not unless(m.group(0))]

    def home(line):
        return [m.group(0) for m in HOME_PATH.finditer(line) if (m.group(1) or m.group(2)).lower() not in NOT_A_PERSON]

    def host(line):
        return [m.group(0) for m in INTERNAL_HOST.finditer(line)
                if not m.group(0).lower().endswith(NOT_INTERNAL)
                and (not code or line[:m.start()].endswith(("//", "@")))]

    def email(text):
        return bool(NOT_AN_ADDRESS.search(text)) or Path(text).suffix.lower() in TEXT | BINARY

    here = re.escape(socket.gethostname())
    out = [("a private key", every(PRIVATE_KEY)), ("a key or token", every(KEY_FORMATS)),
           ("a password in a URL", every(URL_PASSWORD)), ("an e-mail address", every(EMAIL, email)),
           ("a home path", home), ("a private IP address", every(PRIVATE_IP)), ("an internal host name", host),
           ("a source map", every(SOURCE_MAP))]
    if here and here != "localhost":
        out.append(("the name of this computer", every(re.compile(rf"(?:@|//){here}(?![\w-])", re.I))))
    for path in own_paths():
        out.append(("a path of this computer", every(re.compile(re.escape(path) + r"(?![\w-])"))))
    for number, word in enumerate(words, 1):  # the message gives its number, so a log never holds it
        out.append((f"forbidden word {number} of [publish]", every(re.compile(re.escape(word.strip()), re.I))))
    return out


def lines_only(match):
    return "\n" * match.group(0).count("\n")


def unescaped(text):
    simple = {"n": " ", "r": " ", "t": " "}
    return JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)) if m.group(1) else simple.get(m.group(2), m.group(2)), text)


def views(text):
    """The text as it is written and as it is read: with no tags between the letters, and with
    HTML and JSON escapes resolved. Each has the same lines, so a finding names the right one."""
    text = SVG_PATH.sub(lines_only, text)
    found = {text}
    for source in (text, unescaped(text)):
        for shown in (source, TAG.sub(lines_only, source)):
            found.add("\n".join(re.sub(r"[\r\n]", " ", html.unescape(line)) for line in shown.split("\n")))
    return found


def content(path):
    """The text of a site file that a leak could sit in. Of a picture or a font, its readable runs."""
    data = path.read_bytes()
    try:
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        elif path.suffix == ".inv":  # Sphinx's inventory: four lines, then zlib
            head = data.split(b"\n", 4)
            data = b"\n".join(head[:4]) + b"\n" + zlib.decompress(head[4])
    except (OSError, EOFError, IndexError, zlib.error):
        return None
    if path.suffix.lower() in BINARY:
        return " ".join(run.decode() for run in STRINGS.findall(data))
    return data.decode("utf-8", errors="replace")


def source_page(rel):
    """The page a built file came from, when there is one: that is the file to correct."""
    if not rel.endswith("index.html"):
        return ""
    base = rel.removesuffix("index.html").rstrip("/")
    for candidate in (f"{base}.md", f"{base}/index.md".lstrip("/")):
        if (PARALLAX / "pages" / candidate).is_file():
            return f" (from docs/parallax/pages/{candidate})"
    return ""


def find_leaks(site, words):
    """(file, line, what it is, the text) of each leak, in the order of the files."""
    found = []
    for path in sorted(site.rglob("*")):
        rel, suffix = path.relative_to(site).as_posix(), path.suffix.lower()
        if path.is_symlink():
            found.append((rel, 0, "a link to another file", rel))
            continue
        if path.is_dir():
            continue
        active = rules(words, code=suffix in CODE)
        for what, search in active:
            found += [(rel, 0, f"{what}, in the file's name", text) for text in search(rel)]
        if suffix == ".map":
            found.append((rel, 0, "a source map", rel))
            continue
        if path.name not in NAMES and suffix not in TEXT | PACKED | BINARY:
            found.append((rel, 0, "no site file", rel))
            continue
        text = content(path)
        if text is None:
            found.append((rel, 0, "a packed file that the check cannot read", rel))
            continue
        seen = {}
        for view in views(text):
            for number, line in enumerate(view.split("\n"), 1):
                for what, search in active:
                    seen.update(dict.fromkeys((number, what, hit) for hit in search(line)))
        found += [(rel, *hit) for hit in sorted(seen)]
    return found


def allowed(leak, entries):
    """The number of the allow entry that lets this leak pass, or None."""
    for number, entry in enumerate(entries):
        if entry["match"] == leak[3] and fnmatch.fnmatch(leak[0], entry.get("file", "*")):
            return number
    return None


def warnings(site):
    """What a person should know and what stops nothing."""
    out = []
    try:
        found = re.search(r"^repo_url:\s*(\S+)", (PARALLAX / "mkdocs.yml").read_text(), re.M)
    except OSError:
        found = None
    slugs = {s.lower() for s in (slug_of(origin()), slug_of(found.group(1).strip("\"'")) if found else None) if s}
    pages = [p for p in site.rglob("*.html") if any(
        re.search(rf"href=[\"']?https://github\.com/{re.escape(s)}(?![\w-])", p.read_text(errors="replace"), re.I) for s in slugs)]
    if pages:
        out.append(f"{len(pages)} pages link to this project's own repository. When it is private, readers cannot open "
                   "those links, and they show its name. The line `repo_url` of mkdocs.yml puts one on each page.")
    pdfs = len(list(site.rglob("*.pdf")))
    if pdfs:
        out.append(f"{pdfs} PDF files: the check does not see the text in them. Read them yourself.")
    return out


def check(site, cfg):
    """Prints what the check found. True when nothing stops the copy."""
    if not (site / "index.html").is_file():
        print(f"publish: {site} holds no built site (no index.html)")
        return False
    entries = cfg.get("allow", [])
    used, stopped = set(), []
    for leak in find_leaks(site, cfg.get("forbidden", [])):
        number = allowed(leak, entries)
        used.add(number)
        if number is None:
            stopped.append(leak)
    for text in warnings(site):
        print(f"warning: {text}")
    for number, entry in enumerate(entries):
        if number not in used:
            print(f"warning: allow entry {number + 1} of [publish] matches nothing now: take it out")
    for rel, line, what, text in stopped:
        where = f"{rel}:{line}" if line else rel
        print(f"{where}: {what}" + (f": {masked(text)}" if text != rel else "") + source_page(rel))
    if stopped:
        print(f"publish: {len(stopped)} leaks. Nothing is copied. Correct the page and build again. When one is meant "
              "to be public, add it under [[publish.allow]] in parallax.toml, with `match` and `reason`.")
    else:
        print("leak check passed")
    return not stopped


# ---- the copy ---------------------------------------------------------------------------------

def private_folder():
    """A folder only this user can read; in memory when the system has that, so a key meets no disk."""
    memory = Path("/dev/shm")
    return tempfile.TemporaryDirectory(prefix="parallax-", dir=memory if os.access(memory, os.W_OK) else None)


class Target:
    """The public repository, through a working copy that lives as long as the push."""

    def __init__(self, repository, folder, key):
        self.work, self.name = Path(folder, "work"), repository
        self.work.mkdir()
        # A hook of this repository may have started us: its GIT_DIR must not reach the other one.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k.startswith(("GIT_SSH", "GIT_ASKPASS"))}
        self.env.update(TZ="UTC", GIT_TERMINAL_PROMPT="0" if key else "1",
                        GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
                        GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1])
        url = repository
        if SLUG.fullmatch(repository):
            https = origin().startswith("https://") and not key  # the way this person signs in already
            url = f"https://github.com/{repository}.git" if https else f"git@github.com:{repository}.git"
        if key:
            key_file, hosts = Path(folder, "key"), Path(folder, "known_hosts")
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
                                "core.attributesFile=/dev/null", "core.autocrlf=false",
                                "push.followTags=false") for x in ("-c", pair)]
        out = subprocess.run(["git", *quiet, *args], cwd=self.work, env=self.env, capture_output=True, text=True)
        if out.returncode and not may_fail:
            sys.exit(f"publish: `git {args[0]}` failed for {self.name}:\n{out.stderr.strip()}")
        return out

    def fetch(self):
        """The site as it is published now. Refuses a repository that holds something else: a wrong
        name in parallax.toml must not replace another project."""
        heads = [line.split("refs/heads/")[1] for line in self.git("ls-remote", "--heads", "origin").stdout.splitlines()]
        if not heads:
            return
        if BRANCH not in heads:
            sys.exit(f"publish: {self.name} has no branch `{BRANCH}`, but it has others: is it the right repository?")
        self.git("fetch", "-q", "--depth", "1", "origin", BRANCH)
        self.git("reset", "-q", "--hard", "FETCH_HEAD")
        files = set(self.git("ls-files", "-z").stdout.split("\0")) - {""}
        mark = self.work / ".nojekyll"
        if files - STARTER and not (mark.is_file() and not mark.is_symlink() and mark.read_text() == MARK):
            sys.exit(f"publish: {self.name} holds files that parallax did not put there, and a publish replaces every file. "
                     "Name an empty repository in [publish].")

    def replace(self, site):
        """The built site and nothing else. A CNAME stays: GitHub Pages writes it for your own domain."""
        for path in self.work.iterdir():
            if path.name not in (".git", "CNAME"):
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        shutil.copytree(site, self.work, dirs_exist_ok=True)
        (self.work / ".nojekyll").write_text(MARK)

    def push(self):
        self.git("add", "-A", "-f")
        if not self.git("diff", "--cached", "--quiet", may_fail=True).returncode:
            return False
        self.git("commit", "-q", "--no-verify", "-m", MESSAGE)
        self.git("push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}")
        return True


def build(site):
    for command in (["check_docs.py"], ["serve.py", "--build", "-d", str(site)]):
        code = subprocess.run([sys.executable, str(TOOLS / command[0]), *command[1:]], cwd=REPO).returncode
        if code:
            sys.exit(f"publish: {command[0]} failed, so nothing is copied")


def publish(cfg, site, only_check, key):
    with private_folder() as folder:
        if site is None:
            site = Path(folder, "site")
            build(site)
        if not check(site, cfg):
            return 1
        if only_check:
            return 0
        repository = cfg["repository"]
        if os.environ.get("GITHUB_ACTIONS") and SLUG.fullmatch(repository) and not key:
            sys.exit(f"publish: the secret {SECRET} is empty. Run `python3 docs/parallax/tools/publish.py --setup` once.")
        target = Target(repository, folder, key)
        target.fetch()
        target.replace(site)
        pushed = target.push()
        print(f"published to {repository}" if pushed else f"{repository} is up to date: nothing to push")
        if address(repository):
            print(address(repository))
    return 0


# ---- setup ------------------------------------------------------------------------------------

def make_key(repository, project):
    """A new key pair: the private half goes to the project's Actions secret, through standard
    input, and nowhere else. Returns the public half."""
    for tool in ("ssh-keygen", "gh"):
        if not shutil.which(tool):
            sys.exit(f"publish: --setup needs `{tool}`. Without GitHub Actions, use --setup --local.")
    with private_folder() as folder:
        path = Path(folder, "key")
        # -C: without it, the comment holds the name of this person and this computer.
        made = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "parallax-docs", "-f", str(path)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if made.returncode:
            sys.exit("publish: ssh-keygen failed; no key is stored")
        stored = subprocess.run(["gh", "secret", "set", SECRET, "--repo", project], input=path.read_text(),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if stored.returncode:
            sys.exit(f"publish: `gh secret set` failed for {project}, and the key is deleted:\n{stored.stderr.strip()}")
        return path.with_suffix(".pub").read_text().strip()


def setup(cfg, local):
    repository, project = cfg["repository"], slug_of(origin())
    if not SLUG.fullmatch(repository):
        sys.exit("publish: --setup knows GitHub only: `repository` must be \"owner/name\"")
    owner, name = repository.split("/")
    base = f"https://github.com/{repository}"
    steps = [f"Create the public repository, with no file in it:\n   https://github.com/new?owner={owner}&name={name}&visibility=public"]
    if local:
        steps.append("Check that your own Git login can push to it. No key is needed.")
    else:
        if not project:
            sys.exit("publish: --setup stores an Actions secret, and this repository has no GitHub remote `origin`")
        public = make_key(repository, project)
        print(f"The private key is in the Actions secret {SECRET} of {project}, and nowhere else.\n")
        steps.append(f"Add the deploy key to that one repository, and tick \"Allow write access\":\n   {base}/settings/keys/new\n"
                     f"   Title: parallax-docs\n   Key:   {public}\n   If you ran --setup before, delete the old key there.")
    steps.append("Publish once from here: python3 docs/parallax/tools/publish.py"
                 + ("" if local else "\n   Or commit .github/workflows/docs-publish.yml and start it from the Actions tab."))
    steps.append(f"Switch the site on: {base}/settings/pages\n   Source: \"Deploy from a branch\". Branch: {BRANCH}, folder: / (root).")
    steps.append(f"Open {address(repository)}")
    for number, step in enumerate(steps, 1):
        print(f"{number}. {step}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--site", type=Path, metavar="DIR")
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    key = os.environ.pop(SECRET, "")  # before anything else starts, so no other program gets it
    cfg = load_config()
    if args.setup:
        return setup(cfg, args.local)
    return publish(cfg, args.site.resolve() if args.site else None, args.check, key)


if __name__ == "__main__":
    sys.exit(main())
