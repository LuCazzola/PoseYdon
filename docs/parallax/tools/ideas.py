"""An MkDocs hook: fills pages/ideas.md with azimuth's ideas table, one card per idea.

The table lives in the repository, at .skills/azimuth/tickets/ideas.md, where azimuth's scripts
keep it; the page shows it as it is at build time, so the two cannot drift. A page without the
marker below, or a repository without azimuth, is left as it is.
"""
import html
import re
from pathlib import Path

MARKER = "<!-- parallax:ideas -->"
TABLE = Path(".skills/azimuth/tickets/ideas.md")
CODE = re.compile(r"`([^`]+)`")


def repo_root(config):
    return Path(config.config_file_path).resolve().parents[2]  # docs/parallax/mkdocs.yml


def cells(line):
    """The cells of one table row; a `\\|` inside a cell stays in it."""
    parts = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [part.strip().replace("\\|", "|") for part in parts]


def read_ideas(path):
    """Each row of the table under its header: id, noticed, where (the paths), issue."""
    if not path.is_file():
        return None
    rows, header = [], None
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        row = cells(line)
        if header is None:
            header = [name.lower() for name in row]
        elif not set("".join(row)) <= set("-: "):
            entry = dict(zip(header, row))
            entry["paths"] = CODE.findall(entry.get("where", ""))
            entry["id"] = entry.get("id", "").strip("`")
            rows.append(entry)
    return rows


def card(idea):
    paths = " ".join(f"<code>{html.escape(p)}</code>" for p in idea["paths"])
    where = " ".join(sorted({p.lstrip("./").split("/")[0] for p in idea["paths"]}))
    return (f'<article class="px-idea" id="idea-{html.escape(idea["id"])}" data-where="{html.escape(where)}" markdown>\n'
            f'<p class="px-idea__head"><span class="px-idea__id">{html.escape(idea["id"])}</span>'
            f'<span class="px-idea__date">noticed {html.escape(idea.get("noticed", ""))}</span></p>\n'
            f'<p class="px-idea__where">{paths}</p>\n\n'
            f'{idea.get("issue", "")}\n\n</article>')


def render(ideas):
    if ideas is None:
        return f"!!! note \"No ideas table\"\n    This repository has no `{TABLE.as_posix()}`."
    if not ideas:
        return "No idea is open."
    return '<div class="px-ideas" markdown>\n\n' + "\n\n".join(card(i) for i in ideas) + "\n\n</div>"


def on_nav(nav, config, files):
    ideas = read_ideas(repo_root(config) / TABLE)
    for page in nav.pages:
        if page.file.src_uri == "ideas.md" and ideas:
            page.title = f"{page.title} · {len(ideas)}"
    return nav


def on_page_markdown(markdown, page, config, files):
    if MARKER not in markdown:
        return markdown
    return markdown.replace(MARKER, render(read_ideas(repo_root(config) / TABLE)))
