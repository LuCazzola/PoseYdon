#!/usr/bin/env python3
"""Checks docs against the repo with no model in the loop: paths named in docs exist, User
Guide pages name their code, API stubs match the packages, and each ```parallax block has the
shape of its kind and cites only what exists (tools/blocks.py), and each colour of
stylesheets/palette.css that holds text reads on its ground. A pass means paths match, not that
what the docs say is right.

With --style it lists instead the sentences of more than 20 words in the User Guide pages that
follow the short-sentence style (`user_guide_style = "ste100"` in parallax.toml, minus the pages
under `style_pending`). That list is a report for a person or for parallax:dive, not a check."""
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import blocks

PARALLAX = Path(__file__).resolve().parents[1]
REPO = PARALLAX.parents[1]
PAGES = PARALLAX / "pages"
NOT_SOURCE = {"site-packages", "node_modules", "venv", "__pycache__"}
KNOWN_EXTENSIONS = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".sh", ".txt", ".js", ".ts",
                    ".rs", ".go", ".c", ".h", ".cpp", ".ini", ".cfg", ".html", ".css"}
NOT_A_PATH = re.compile(r"[\s<>*{}$]|://")
EXTENSION = re.compile(r"\.[A-Za-z][A-Za-z0-9]*$")
CODE_LINE = re.compile(r"^Code:\s+(.*)$")
INLINE = re.compile(r"`([^`\n]+)`")


def load_config():
    try:
        with (PARALLAX / "parallax.toml").open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(print(f"parallax.toml: cannot read it: {e}") or 1)


def is_ignored_dir(path):
    return any(part.startswith(".") or part in NOT_SOURCE for part in path.parts)


def git_files():
    """The files a clean clone would hold: tracked, or new and not ignored. None outside git.
    A file only git-ignored folders hold (a built corpus, a cache) is not among them, so the
    check says the same in a working copy and in CI."""
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return None
    files = {p for p in out.stdout.split("\0") if p}
    return files | {parent.as_posix() for p in files for parent in Path(p).parents} - {"."}


KNOWN = git_files()


def exists(path):
    """On disk, and in git's view of the repository when there is one."""
    if not path.exists():
        return False
    rel = os.path.relpath(path, REPO)
    return KNOWN is None or rel == "." or rel.startswith("..") or Path(rel).as_posix() in KNOWN


def repo_filenames():
    """The names a bare file name in a page may refer to."""
    if KNOWN is not None:
        return {Path(p).name for p in KNOWN}
    return {p.name for p in REPO.rglob("*") if not is_ignored_dir(p.relative_to(REPO))}


def looks_like_path(token):
    """A known extension makes it a path; otherwise only a real top-level entry does, so
    `nowhere/b` stays prose."""
    if NOT_A_PATH.search(token) or token.startswith(("/", "..", "~")):
        return False
    if Path(token).suffix in KNOWN_EXTENSIONS:
        return True
    return "/" in token and exists(REPO / token.removeprefix("./").split("/")[0])


def path_exists(token, roots, names):
    return ("/" not in token and token in names) or any(exists(root / token) for root in roots)


def page_lines(page):
    fenced = False
    for number, line in enumerate(page.read_text().splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            yield number, line


def check_page(page, rel, require_code_line, names):
    problems, has_code_line = [], False
    for number, line in page_lines(page):
        code_line = CODE_LINE.match(line)
        if code_line:
            has_code_line = True
            tokens = [t.strip(" `") for t in code_line.group(1).split(",")]
            problems += [f"{rel}:{number}: missing path {t}" for t in tokens if not exists(REPO / t)]
            continue
        problems += [f"{rel}:{number}: missing path {t}" for t in INLINE.findall(line)
                     if looks_like_path(t) and not path_exists(t, (REPO, PAGES, page.parent), names)]
    if require_code_line and not has_code_line:
        problems.append(f"{rel}:1: User Guide page has no Code: line")
    return problems + check_blocks(page, rel)


FENCE = re.compile(r"^(\s*)(`{3,})\s*(\S*)\s*$")
DIV_OPEN = re.compile(r"<div\b[^>]*>")
HEADING_ID = re.compile(r"^#{2,4}\s.*\{[^}]*#([\w-]+)[^}]*\}\s*$")
DATA_PART = re.compile(r'data-part="([\w-]+)"')


def page_blocks(lines):
    """(line number of the fence, text) of each ```parallax block; and the numbers of fenced lines."""
    found, fenced, inside = [], set(), None
    for number, line in enumerate(lines, 1):
        fence = FENCE.match(line)
        if inside is None and fence:
            inside = (fence.group(1), fence.group(2), number, fence.group(3) == "parallax", [])
        elif inside and fence and fence.group(2) == inside[1] and not fence.group(3):
            if inside[3]:
                found.append((inside[2], "\n".join(text[len(inside[0]):] for text in inside[4])))
            fenced.add(number)
            inside = None
            continue
        elif inside:
            inside[4].append(line)
        if inside:
            fenced.add(number)
    return found, fenced


def media_path(token):
    """A picture or clip, named from the pages folder: that is where the site serves it from."""
    return PAGES / token if exists(PAGES / token) else None


def commit_time(path):
    rel = os.path.relpath(path, REPO)
    if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip():
        return float("inf")  # changed and not committed yet: as new as can be
    out = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%ct", "--", rel], capture_output=True, text=True)
    return int(out.stdout.strip()) if out.stdout.strip() else None


def stale(source, makers):
    """True when the script or an input of a generated file was committed after the file."""
    if KNOWN is None:
        return False
    mine, theirs = commit_time(source), [commit_time(REPO / maker) for maker in makers]
    return mine is not None and all(t is not None for t in theirs) and mine < max(theirs)


def check_blocks(page, rel):
    """Problems of the page's parallax blocks, and of its stories: a story is a
    `<div class="parallax-story">` with one sticky `parallax-figure` and numbered sections, and
    each section's id must name a part of the figure, because that id is what lights the part."""
    lines = page.read_text().splitlines()
    found, fenced = page_blocks(lines)
    problems, ids_at = [], {}
    for number, source in found:
        wrong, ids = blocks.check(source, lambda p: exists(REPO / p), media_path, stale)
        problems += [f"{rel}:{number}: {message}" for message in wrong]
        ids_at[number] = ids
    depth, story, figure = 0, None, None
    for number, line in enumerate(lines, 1):
        if number in fenced:
            if figure and number in ids_at:
                story["parts"] += ids_at[number]
            continue
        for tag in DIV_OPEN.findall(line):
            depth += 1
            kind = next((k for k in ("story", "figure", "steps", "end", "overview", "short") if f"parallax-{k}" in tag), None)
            if kind and "markdown" not in tag:
                problems.append(f"{rel}:{number}: the parallax-{kind} div needs the `markdown` attribute, or its content is not rendered")
            if kind == "story":
                story = {"line": number, "depth": depth, "figures": 0, "parts": [], "sections": []}
            elif kind == "figure" and story:
                story["figures"] += 1
                figure = depth
        if story and figure:
            story["parts"] += DATA_PART.findall(line)
        elif story and (heading := HEADING_ID.match(line)):
            story["sections"].append((number, heading.group(1)))
        for _ in range(line.count("</div>")):
            if figure == depth:
                figure = None
            if story and story["depth"] == depth:
                problems += story_problems(rel, story)
                story = None
            depth -= 1
    return problems


def story_problems(rel, story):
    problems = []
    if story["figures"] != 1:
        problems.append(f"{rel}:{story['line']}: a story has one `parallax-figure`, this one has {story['figures']}")
    if len(story["sections"]) < 2:
        problems.append(f"{rel}:{story['line']}: a story has at least two sections with an id (`## 1) Title {{#id}}`)")
    if story["parts"]:
        problems += [f"{rel}:{number}: the section `{name}` names no part of the figure ({', '.join(story['parts'])})"
                     for number, name in story["sections"] if name not in story["parts"]]
    return problems


MAX_WORDS = 20
NOT_PROSE = re.compile(r"^\s*(\||#|<|!!!|\?\?\?|Code:|---|===|:::|\[\^)")
SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[`*_]*[A-Z0-9])")


def paragraphs(page):
    """(line number, text) of each prose paragraph or list item, outside code fences, tables and HTML."""
    start, parts = None, []
    for number, line in list(page_lines(page)) + [(None, "")]:
        text = line.strip()
        item = re.match(r"([-*+]|\d+[.)])\s+", text)
        if not text or NOT_PROSE.match(line) or item:
            if parts:
                yield start, " ".join(parts)
            start, parts = None, []
            if not item:
                continue
            text = text[item.end():]
        if start is None:
            start = number
        parts.append(text)


def long_sentences(page, rel):
    found = []
    for number, text in paragraphs(page):
        text = re.sub(r"`[^`]*`", "code", text)                 # a quoted name is one word
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # a link reads as its text
        for sentence in SENTENCE_END.split(text):
            words = [w for w in sentence.split() if re.search(r"\w", w)]
            if len(words) > MAX_WORDS:
                found.append(f"{rel}:{number}: {len(words)} words: {' '.join(words[:8])} ...")
    return found


def check_style(cfg):
    if cfg.get("user_guide_style") != "ste100":
        return ["parallax.toml: user_guide_style is not \"ste100\": no page claims the short-sentence style"]
    pending = set(cfg.get("style_pending", []))
    found = []
    for page in sorted((PAGES / "user-guide").rglob("*.md")):
        if page.relative_to(PAGES).as_posix() not in pending:
            found += long_sentences(page, page.relative_to(REPO))
    return found


def packages(root):
    return {".".join(p.parent.relative_to(root).parts): p.parent for p in root.rglob("__init__.py")
            if not is_ignored_dir(p.parent.relative_to(root))}


def check_api_stubs(cfg):
    api = PAGES / "api"
    if not api.is_dir():
        return []
    problems, found = [], {}
    for source in cfg.get("source_roots", []):
        found.update({name: (path, api / path.relative_to(REPO / source) / "index.md")
                      for name, path in packages(REPO / source).items()})
    for name, (path, stub) in found.items():
        if not stub.is_file():
            problems.append(f"{stub.relative_to(REPO)}: missing API stub for {name}")
            continue
        text = stub.read_text()
        wanted = [name] + [f"{name}.{m.stem}" for m in path.glob("*.py") if m.name != "__init__.py"]
        problems += [f"{stub.relative_to(REPO)}: stub skips {w}" for w in wanted if f"::: {w}\n" not in text]
    stubs = {stub for _, stub in found.values()}
    nav = (PARALLAX / "mkdocs.yml").read_text()
    for stub in api.rglob("*.md"):
        rel = stub.relative_to(PAGES)
        if stub not in stubs:
            problems.append(f"{rel}: stub for a package that no longer exists")
        if str(rel) not in nav:
            problems.append(f"{rel}: not in the mkdocs nav")
    return problems

# The colours of stylesheets/palette.css that hold text, and the ground each is read on.
# Material's dark ground is hsl(225, 15%, 14%).
GROUNDS = {"light": "#ffffff", "dark": "#1e2129"}
TEXT_PAIRS = [("--px-lead-1", "ground", "links"), ("--px-lead-2-deep", "ground", "lead-2 text"),
              ("--px-ink", "ground", "headings"), ("#ffffff", "--px-lead-1-deep", "the current page and the next-page band")]
MIN_CONTRAST = 4.5
COLOUR = re.compile(r"(--px-[\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\b")


def luminance(hex_colour):
    def channel(c):
        c = int(c, 16) / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(hex_colour[i:i + 2]) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def check_palette():
    path = PAGES / "stylesheets" / "palette.css"
    if not path.is_file():
        return []
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.S)
    light = dict(COLOUR.findall(text.split("[data-md-color-scheme")[0]))
    dark = dict(light, **dict(COLOUR.findall("".join(text.split("[data-md-color-scheme")[1:]))))
    problems = []
    for scheme, colours in (("light", light), ("dark", dark)):
        colours = dict(colours, ground=GROUNDS[scheme])
        for fg, bg, use in TEXT_PAIRS:
            a, b = colours.get(fg, fg), colours.get(bg, bg)
            if a.startswith("#") and b.startswith("#") and contrast(a, b) < MIN_CONTRAST:
                problems.append(f"{path.relative_to(REPO)}: {scheme}: {fg} on {bg} ({use}) has {contrast(a, b):.1f}:1, below {MIN_CONTRAST}:1")
    return problems


def main():
    cfg = load_config()
    if "--style" in sys.argv[1:]:
        found = check_style(cfg)
        print("\n".join(found) or "style report: no sentence over 20 words")
        return 1 if found else 0
    guide = PAGES / "user-guide"
    names = repo_filenames()
    problems = []
    for page in sorted(PAGES.rglob("*.md")):
        rel = page.relative_to(REPO)
        needs_code = page.is_relative_to(guide) and page.name != "index.md"
        problems += check_page(page, rel, needs_code, names)
    problems += check_api_stubs(cfg)
    problems += check_palette()
    print("\n".join(problems) or "docs check passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
