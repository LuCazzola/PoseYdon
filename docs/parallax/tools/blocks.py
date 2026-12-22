"""The declarative blocks of the User Guide: a ```parallax fence holds a small YAML text that
`pages/javascripts/parallax.js` draws (flow, states, plot, compare, tabs, media). This module
reads that text and checks it: the shape of each kind, and that every path it cites exists.
`check_docs.py` calls it; it needs only the standard library.

The YAML is a fixed subset, the same one parallax.js reads: mappings and lists nested by
indentation, `key: |` for a block of text, inline lists `[a, b]`, and scalars (text, quoted
text, numbers, true, false). Quote a text that holds `: ` or starts with `[`, `-` or `#`."""
import re

KEY = re.compile(r"^([A-Za-z_][\w-]*):(?:\s+(.*))?$")
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
ID = re.compile(r"^[a-z][a-z0-9-]*$")
FUNCTIONS = {"min", "max", "abs", "sqrt", "exp", "log", "sin", "cos", "floor", "ceil", "pow"}
EXPR_TOKEN = re.compile(r"\s*(\d+\.?\d*|\.\d+|[A-Za-z_]\w*|\*\*|[-+*/^(),])")
IMAGES = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIDEOS = {".mp4", ".webm"}


class BlockError(ValueError):
    pass


def split_list(inner):
    """The entries of an inline list: split at commas, except inside a quoted entry ("a, b")."""
    parts, part, quote = [], "", ""
    for ch in inner:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'" and not part.strip():
            quote = ch
        elif ch == ",":
            parts.append(part)
            part = ""
            continue
        part += ch
    return [*parts, part]


def scalar(text):
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [scalar(part.strip()) for part in split_list(inner)] if inner else []
    if text in ("true", "false"):
        return text == "true"
    if NUMBER.match(text):
        return float(text) if "." in text else int(text)
    return text


def parse(text):
    """The block's text as nested dicts and lists. Raises BlockError with the line number."""
    raw = text.splitlines()
    rows = [[len(line) - len(line.lstrip(" ")), line.strip(), number] for number, line in enumerate(raw, 1)]
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(rows) and (not rows[pos][1] or rows[pos][1].startswith("#")):
            pos += 1
        return pos < len(rows)

    def literal(indent):
        nonlocal pos
        lines = []
        while pos < len(rows) and (not rows[pos][1] or rows[pos][0] > indent):
            lines.append(raw[pos])
            pos += 1
        while lines and not lines[-1].strip():
            lines.pop()
        cut = min((len(line) - len(line.lstrip(" ")) for line in lines if line.strip()), default=0)
        return "\n".join(line[cut:] for line in lines)

    def value_after(rest, indent):
        if rest == "|":
            return literal(indent)
        if rest:
            if skip() and rows[pos][0] > indent:
                raise BlockError(f"line {rows[pos][2]}: this line is indented under a value that is already complete")
            return scalar(rest)
        if skip() and rows[pos][0] > indent:
            return node(rows[pos][0])
        return None

    def is_item(row):
        return row[1] == "-" or row[1].startswith("- ")

    def node(indent):
        nonlocal pos
        if not is_item(rows[pos]):
            return mapping(indent)
        items = []
        while skip() and rows[pos][0] == indent and is_item(rows[pos]):
            rest = rows[pos][1][1:].strip()
            if KEY.match(rest):  # `- key: value` opens a mapping whose other keys sit two columns in
                rows[pos][0], rows[pos][1] = indent + 2, rest
                items.append(mapping(indent + 2))
            else:
                pos += 1
                items.append(value_after(rest, indent))
        if skip() and rows[pos][0] > indent:
            raise BlockError(f"line {rows[pos][2]}: unexpected indentation")
        return items

    def mapping(indent):
        nonlocal pos
        out = {}
        while skip() and rows[pos][0] == indent:
            match = KEY.match(rows[pos][1])
            if not match:
                raise BlockError(f"line {rows[pos][2]}: expected `key: value`")
            if match.group(1) in out:
                raise BlockError(f"line {rows[pos][2]}: the key `{match.group(1)}` is given twice")
            pos += 1
            out[match.group(1)] = value_after((match.group(2) or "").strip(), indent)
        if skip() and rows[pos][0] > indent:
            raise BlockError(f"line {rows[pos][2]}: unexpected indentation")
        return out

    if not skip():
        raise BlockError("the block is empty")
    data = node(rows[pos][0])
    if skip():
        raise BlockError(f"line {rows[pos][2]}: this line is indented less than the block's first line")
    return data


# ---- the shape of each kind -------------------------------------------------------------

def text(value):
    return isinstance(value, str) and bool(value.strip())


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def paths_of(value):
    return value if isinstance(value, list) else [value]


class Checker:
    """Collects what is wrong with one block. `exists(path)` says whether a repository path
    exists; `media(path)` resolves a media path (from the page or the pages folder) or None."""

    def __init__(self, exists, media, stale):
        self.exists, self.media, self.stale = exists, media, stale
        self.problems = []

    def bad(self, message):
        self.problems.append(message)

    def keys(self, where, mapping, required, optional=()):
        if not isinstance(mapping, dict):
            self.bad(f"{where} must be a mapping of keys")
            return False
        for key in required:
            if mapping.get(key) is None:
                self.bad(f"{where} lacks `{key}`")
        for key in mapping:
            if key not in (*required, *optional):
                self.bad(f"{where} has an unknown key `{key}`")
        return all(mapping.get(key) is not None for key in required)

    def code(self, where, mapping):
        for path in paths_of(mapping.get("code") or []):
            if not text(path) or not self.exists(path):
                self.bad(f"{where}: missing path {path}")

    def parts(self, where, items, optional=()):
        """A list of parts, each with a unique `id` and a `label`. Returns the ids."""
        if not isinstance(items, list) or len(items) < 2:
            self.bad(f"{where} must list at least two entries")
            return []
        ids = []
        for index, item in enumerate(items, 1):
            if not self.keys(f"{where} {index}", item, ("id", "label"), ("text", "code", *optional)):
                continue
            if not (isinstance(item["id"], str) and ID.match(item["id"])):
                self.bad(f"{where} {index}: `id` must be lower-case letters, digits and dashes, starting with a letter")
            elif item["id"] in ids:
                self.bad(f"{where} {index}: the id `{item['id']}` is used twice")
            ids.append(item["id"])
            self.code(f"{where} `{item['id']}`", item)
        return ids

    def link(self, where, value):
        """`#anchor`, or a page named from the pages folder (`user-guide/setup.md`, opt. `#anchor`)."""
        if value is None:
            return
        page = value.split("#")[0] if isinstance(value, str) else None
        if not text(value) or (page and not (page.endswith(".md") and self.media(page))):
            self.bad(f"{where}: `link` must be `#anchor` or a page from the pages folder, and {value} is neither")

    # Which keys each flow layout reads, beyond the ones every layout reads.
    FLOW_KEYS = {"row": ("above", "below"), "down": (), "ring": ("centre", "centre_note", "play"),
                 "cards": ("forward", "back", "ends"), "two-way": ("forward", "back", "turn"), "tree": ()}
    FLOW_STEP_KEYS = {"cards": ("tag", "caption", "state"), "two-way": ("way", "via"), "tree": ("value",)}

    def flow(self, data):
        """Steps in order, in one of six layouts; the keys a layout does not read are refused."""
        layout = data.get("layout")
        if layout is None:
            layout = "row"
        if layout not in self.FLOW_KEYS:
            self.bad(f"`layout` must be one of {', '.join(f'`{k}`' for k in self.FLOW_KEYS)}")
            return []
        for key in ("above", "below", "forward", "back", "ends", "turn", "centre", "centre_note", "play"):
            if data.get(key) is not None and key not in self.FLOW_KEYS[layout]:
                self.bad(f"`{key}` is not read by `layout: {layout}`")
        mine = self.FLOW_STEP_KEYS.get(layout, ())
        before = len(self.problems)
        ids = self.parts("step", data.get("steps"), ("only", "note", "tone", "fields", "link", "tag", "value", "way", "via", "caption", "state"))
        steps = [s for s in data.get("steps") or [] if isinstance(s, dict)]
        # One stage told per variant: two steps may share an id when no variant shows both.
        for sid in {i for i in ids if ids.count(i) > 1}:
            onlys = [set(map(str, paths_of(s.get("only") or []))) for s in steps if s.get("id") == sid]
            if all(onlys) and sum(len(o) for o in onlys) == len(set().union(*onlys)):
                self.problems[before:] = [m for m in self.problems[before:] if f"the id `{sid}` is used twice" not in m]
        for step in steps:
            where = f"step `{step.get('id')}`"
            self.tone(where, step.get("tone"))
            self.link(where, step.get("link"))
            for key in ("tag", "value", "way", "via", "caption", "state"):
                if step.get(key) is not None and key not in mine:
                    self.bad(f"{where}: `{key}` is not read by `layout: {layout}`")
            fields = step.get("fields")
            if fields is not None and not (isinstance(fields, dict) and fields and all(text(str(v)) for v in fields.values())):
                self.bad(f"{where}: `fields` must map a name to a short text (`Writes: out/*.json`)")
            if step.get("way") not in (None, "back"):
                self.bad(f"{where}: `way` can only be `back` (the bottom row)")
            via = step.get("via")
            if via is not None and not (text(via) or (isinstance(via, list) and 0 < len(via) <= 2 and all(text(str(v)) for v in via))):
                self.bad(f"{where}: `via` is a word, or a list of one or two (over and under the arrow)")
        if data.get("selected") is not None and data["selected"] not in ids:
            self.bad(f"`selected` names `{data['selected']}`, which is not a step")
        if steps and data.get("selected") is not None and not any(s.get(k) for s in steps for k in ("text", "code", "fields")):
            self.bad("`selected` needs steps that say something (`text`, `code` or `fields`): this flow is still")
        for key in ("above", "below"):
            if data.get(key) is not None and self.keys(f"`{key}`", data[key], ("label",), ("text", "code", "link")):
                self.code(f"`{key}`", data[key])
                self.link(f"`{key}`", data[key].get("link"))
        ends = data.get("ends")
        if ends is not None and not (isinstance(ends, list) and len(ends) == 2
                                     and all(self.keys("an end", e, ("label",), ("note",)) for e in ends)):
            self.bad("`ends` lists two entries, each a `label` with an optional `note`: the first and the last")
        if data.get("play") not in (None, True, False):
            self.bad("`play` must be true or false")
        variants, names = data.get("variants") or [], []
        if not isinstance(variants, list):
            variants = [None]
        for variant in variants:
            if text(variant):
                names.append(variant)
            elif isinstance(variant, dict) and self.keys("a variant", variant, ("label",), ("note",)):
                names.append(str(variant["label"]))
            else:
                self.bad("`variants` lists names, or entries with a `label` and a `note`")
        if data.get("variants_label") is not None and not names:
            self.bad("`variants_label` names the switch of `variants`, and there are none")
        for step in steps:
            for name in paths_of(step.get("only") or []):
                if name not in names:
                    self.bad(f"step `{step.get('id')}`: `only` names `{name}`, which is not in `variants`")
        return ids

    def states(self, data):
        ids = self.parts("state", data.get("states"))
        transitions = data.get("transitions")
        if not isinstance(transitions, list) or not transitions:
            self.bad("`transitions` must list at least one entry")
            return ids
        for index, move in enumerate(transitions, 1):
            if self.keys(f"transition {index}", move, ("from", "to"), ("label",)):
                for end in ("from", "to"):
                    if move[end] not in ids:
                        self.bad(f"transition {index}: `{end}` names `{move[end]}`, which is not a state")
        return ids

    def plot(self, data):
        """With `y`: a curve y = expr. Without `y`: a number line of `marks`."""
        line = data.get("y") is None
        axes = ("x",) if line else ("x", "y")
        for axis in axes:
            if self.keys(f"`{axis}`", data.get(axis), ("min", "max") if line else ("label", "min", "max"), ("label",) if line else ()):
                if not (number(data[axis]["min"]) and number(data[axis]["max"]) and data[axis]["min"] < data[axis]["max"]):
                    self.bad(f"`{axis}`: `min` and `max` must be numbers, `min` below `max`")
        names = set()
        param = data.get("param")
        if param is not None and self.keys("`param`", param, ("name", "min", "max"), ("label", "step", "value")):
            names.add(param["name"])
            if not all(number(param[k]) for k in ("min", "max", *(k for k in ("step", "value") if k in param))):
                self.bad("`param`: `min`, `max`, `step` and `value` must be numbers")
        if line:
            if data.get("expr") is not None:
                self.bad("`expr` needs `y`; a number line places its `marks` instead")
            marks = data.get("marks")
            if not isinstance(marks, list) or not marks:
                self.bad("a plot without `y` is a number line: `marks` must list its dots")
                marks = []
            for index, mark in enumerate(marks, 1):
                if not self.keys(f"mark {index}", mark, ("label", "x"), ("tone",)):
                    continue
                self.tone(f"mark {index}", mark.get("tone"))
                if isinstance(mark["x"], str):
                    if not names:
                        self.bad(f"mark {index}: an `x` that is an expression needs a `param`")
                    else:
                        self.expression(f"mark {index} `x`", mark["x"], names)
                elif not number(mark["x"]):
                    self.bad(f"mark {index}: `x` must be a number or an expression of the parameter")
        else:
            if data.get("marks") is not None:
                self.bad("`marks` belong to a number line: a plot with no `y`")
            expr = data.get("expr")
            if not text(expr):
                self.bad("`expr` must give y as an expression of x")
            else:
                self.expression("`expr`", expr, names | {"x"})
        self.code("plot", data)

    def expression(self, where, expr, names):
        rest = str(expr).strip()
        while rest:
            match = EXPR_TOKEN.match(rest)
            if not match:
                self.bad(f"{where}: cannot read `{rest[:12]}`")
                return
            token = match.group(1)
            if re.match(r"[A-Za-z_]", token) and token not in names | FUNCTIONS:
                self.bad(f"{where} uses `{token}`: only {', '.join(sorted(names))} and {', '.join(sorted(FUNCTIONS))} are known")
            rest = rest[match.end():].strip()

    def generated(self, where, data, sources):
        """A picture or clip is made by a script of the repository, never by hand."""
        script = data.get("script")
        if not text(script) or not self.exists(script):
            self.bad(f"{where}: `script` must name the repository script that makes the file (missing path {script})")
            return
        inputs = [p for p in paths_of(data.get("inputs") or [])]
        for path in inputs:
            if not self.exists(path):
                self.bad(f"{where}: missing path {path}")
        for source in sources:
            if self.stale(source, [script, *inputs]):
                self.bad(f"{where}: {source} is older than what makes it; run {script} again")

    def source(self, where, path, extensions):
        if not text(path):
            self.bad(f"{where} lacks a file")
            return None
        found = self.media(path)
        if found is None:
            self.bad(f"{where}: missing path {path}")
        elif not path.lower().endswith(tuple(extensions)):
            self.bad(f"{where}: {path} must be one of {', '.join(sorted(extensions))}")
        return found

    def compare(self, data):
        images = []
        for side in ("before", "after"):
            pane = data.get(side)
            if not self.keys(f"`{side}`", pane, ("label",), ("image", "text", "svg", "tone")):
                continue
            self.tone(f"`{side}`", pane.get("tone"))
            if sum(pane.get(k) is not None for k in ("image", "text", "svg")) != 1:
                self.bad(f"`{side}` takes one of `image`, `text` or `svg`")
            elif pane.get("svg") is not None and not str(pane["svg"]).lstrip().startswith("<svg"):
                self.bad(f"`{side}`: `svg` must be an inline <svg> drawing")
            elif pane.get("image") is not None:
                images.append(self.source(f"`{side}`", pane["image"], IMAGES))
        if images:
            self.generated("compare", data, [p for p in images if p])

    def tabs(self, data):
        tabs = data.get("tabs")
        if not isinstance(tabs, list) or len(tabs) < 2:
            self.bad("`tabs` must list at least two entries")
            return
        for index, tab in enumerate(tabs, 1):
            if self.keys(f"tab {index}", tab, ("label", "text"), ("lang", "mark", "note", "facts")) and not text(tab["text"]):
                self.bad(f"tab {index}: `text` is empty")
            elif isinstance(tab, dict) and not all(isinstance(n, int) and n > 0 for n in paths_of(tab.get("mark") or [])):
                self.bad(f"tab {index}: `mark` lists line numbers, counted from 1")
            if isinstance(tab, dict) and tab.get("facts") is not None and not text(tab["facts"]):
                self.bad(f"tab {index}: `facts` is one line of text, such as \"size: 2 · cached: yes\"")


    def tone(self, where, value):
        if value is not None and value not in TONES:
            self.bad(f"{where}: `tone` must be one of {', '.join(TONES)}")

    def cards(self, data):
        """A few parts side by side; or, with `from: chapters`, the pages that follow this one."""
        for key, allowed in (("layout", ("grid", "list", "stack")), ("edge", ("top", "left", "none")),
                             ("titles", ("code",)), ("from", ("chapters",)), ("filter", ("tags", "folder"))):
            if data.get(key) is not None and data[key] not in allowed:
                names = [f"`{v}`" for v in allowed]
                self.bad(f"`{key}` must be {', '.join(names[:-1]) + ' or ' if len(names) > 1 else ''}{names[-1]}")
        if data.get("clamp") is not None and not (isinstance(data["clamp"], int) and not isinstance(data["clamp"], bool) and data["clamp"] >= 40):
            self.bad("`clamp` must be a whole number of characters, 40 or more")
        cards = data.get("cards")
        if data.get("from") is not None:
            if cards is not None:
                self.bad("`from: chapters` makes the cards: leave out `cards`")
            return
        if not isinstance(cards, list) or not cards:
            self.bad("`cards` must list at least one card (or the block says `from: chapters`)")
            return
        ids = []
        for index, card in enumerate(cards, 1):
            if not self.keys(f"card {index}", card, (), ("title", "chips", "picked", "text", "code", "tone", "id", "badge", "meta", "tags")):
                continue
            if all(card.get(key) is None for key in ("title", "badge", "text")):
                self.bad(f"card {index} needs a `title`, a `badge` or a `text`")
            self.tone(f"card {index}", card.get("tone"))
            self.code(f"card {index}", card)
            if card.get("id") is not None:
                if not (isinstance(card["id"], str) and ID.match(card["id"])):
                    self.bad(f"card {index}: `id` must be lower-case letters, digits and dashes, starting with a letter")
                elif card["id"] in ids:
                    self.bad(f"card {index}: the id `{card['id']}` is used twice")
                ids.append(card["id"])
            chips = [str(c) for c in paths_of(card.get("chips") or [])]
            for chip in paths_of(card.get("picked") or []):
                if str(chip) not in chips:
                    self.bad(f"card {index}: `picked` names `{chip}`, which is not in `chips`")
        if data.get("filter") is not None and not any(card.get("tags") for card in cards if isinstance(card, dict)):
            self.bad("`filter` sorts the cards by their `tags`, and no card has any")

    def cells(self, data):
        """Two forms: `groups` (one row in named groups) or `legend` and `cases` (rows per case)."""
        if (data.get("groups") is None) == (data.get("cases") is None):
            self.bad("a cells block has either `groups` or `legend` and `cases`")
            return []
        if data.get("groups") is not None:
            for key in ("legend", "steps", "run", "slider", "noise", "key"):
                if data.get(key) is not None:
                    self.bad(f"`{key}` belongs to the `cases` form, not to `groups`")
            ids = self.parts("group", data["groups"], ("width", "tone"))
            for group in data["groups"] if isinstance(data["groups"], list) else []:
                if isinstance(group, dict):
                    if not (isinstance(group.get("width"), int) and group["width"] > 0):
                        self.bad(f"group `{group.get('id')}`: `width` must be a whole number above 0")
                    self.tone(f"group `{group.get('id')}`", group.get("tone"))
            if data.get("selected") is not None and data["selected"] not in ids:
                self.bad(f"`selected` names `{data['selected']}`, which is not a group id")
            return ids
        legend = data.get("legend")
        if not isinstance(legend, dict) or not legend:
            self.bad("`legend` must map each letter to a mark (`label`, opt. `tone`, `ramp`, `fixed`)")
            legend = {}
        for letter, mark in legend.items():
            if len(letter) != 1:
                self.bad(f"legend: `{letter}` must be one letter")
            if self.keys(f"legend `{letter}`", mark, ("label",), ("tone", "ramp", "fixed")):
                self.tone(f"legend `{letter}`", mark.get("tone"))
                ramp = mark.get("ramp")
                if ramp is not None:
                    if mark.get("tone") is not None:
                        self.bad(f"legend `{letter}`: give `tone` or `ramp`, not both")
                    if not (isinstance(ramp, list) and len(ramp) == 2):
                        self.bad(f"legend `{letter}`: `ramp` must list two tones")
                    else:
                        for tone in ramp:
                            self.tone(f"legend `{letter}` ramp", tone)
        cases = data.get("cases")
        if not isinstance(cases, list) or not cases:
            self.bad("`cases` must list at least one case")
            return []
        labels = []
        for index, case in enumerate(cases, 1):
            if not self.keys(f"case {index}", case, ("label", "rows"), ("text",)):
                continue
            labels.append(str(case["label"]))
            rows = case["rows"] if isinstance(case["rows"], list) else []
            if not rows:
                self.bad(f"case {index}: `rows` must list at least one row")
            for n, row in enumerate(rows, 1):
                if self.keys(f"case {index} row {n}", row, ("cells",), ("label",)):
                    unknown = sorted(set(str(row["cells"])) - set(legend))
                    if unknown:
                        self.bad(f"case {index} row {n}: the letters {', '.join(unknown)} are not in `legend`")
        if data.get("selected") is not None and str(data["selected"]) not in labels:
            self.bad(f"`selected` names `{data['selected']}`, which is not the label of a case")
        if data.get("steps") is not None and not (isinstance(data["steps"], int) and data["steps"] > 0):
            self.bad("`steps` must be a whole number above 0")
        for key in ("run", "slider", "noise"):
            if data.get(key) is not None and data.get("steps") is None:
                self.bad(f"`{key}` needs `steps`")
        if data.get("noise") not in (None, "fade", "cells"):
            self.bad("`noise` must be `fade` or `cells`")
        if data.get("key") not in (None, "words", "swatches"):
            self.bad("`key` must be `words` or `swatches`")
        return []

    def status(self, data):
        items, modes = data.get("items"), paths_of(data.get("modes") or [])
        legend = data.get("legend") or {}
        if not isinstance(legend, dict):
            self.bad("`legend` must map each state to a tone, or to a `label` and a `tone`")
            legend = {}
        for state, mark in legend.items():
            if isinstance(mark, dict):
                if self.keys(f"legend `{state}`", mark, (), ("label", "tone")):
                    self.tone(f"legend `{state}`", mark.get("tone"))
            else:
                self.tone(f"legend `{state}`", mark)
        if data.get("layout") not in (None, "grid", "list"):
            self.bad("`layout` must be `grid` or `list`")
        if data.get("labels") not in (None, "code"):
            self.bad("`labels` must be `code` (the labels in the code face) or left out")
        if not isinstance(items, list) or not items:
            self.bad("`items` must list at least one entry")
            return
        for index, item in enumerate(items, 1):
            if not self.keys(f"item {index}", item, ("label",), ("text", "state", "states", "value", "tone")):
                continue
            self.tone(f"item {index}", item.get("tone"))
            if modes:
                states = item.get("states")
                if not isinstance(states, dict) or any(states.get(m) is None for m in modes):
                    self.bad(f"item {index}: `states` must give a state for each mode ({', '.join(map(str, modes))})")
            elif item.get("state") is None and item.get("value") is None and data.get("layout") != "list":
                self.bad(f"item {index} lacks `state` (only a list may leave it out)")

    def matrix(self, data):
        labels, rows, columns = data.get("labels"), data.get("rows"), data.get("columns")
        if not isinstance(labels, list) or len(labels) < 2:
            self.bad("`labels` must list at least two names")
            return
        width = len(labels)
        if columns is not None:
            if not isinstance(columns, list) or len(columns) < 1:
                self.bad("`columns` must list the names of the columns")
            else:
                width = len(rows[0]) if isinstance(rows, list) and rows and isinstance(rows[0], list) else len(columns)
                if len(columns) not in (width, width + 1):
                    self.bad(f"`columns` must name the {width} columns, or one more: the column of the labels first")
        if not isinstance(rows, list) or len(rows) != len(labels) or not all(isinstance(r, list) and len(r) == width for r in rows):
            self.bad(f"`rows` must hold {len(labels)} rows of {width} values, one row per label")
        if data.get("mark") is not None and data["mark"] not in labels:
            self.bad("`mark` must name one of `labels`")
        tones = data.get("tones")
        if tones is not None:
            if not isinstance(tones, dict) or not tones:
                self.bad("`tones` must map each word to a tone")
            else:
                for word, tone in tones.items():
                    self.tone(f"tones `{word}`", tone)
        if data.get("shade") not in (None, "up", "down"):
            self.bad("`shade` must be `up` (larger is darker) or `down` (smaller is darker)")
        for key in ("numbers", "headers"):
            if data.get(key) not in (None, True, False):
                self.bad(f"`{key}` must be `true` or `false`")
        if (data.get("numbers") is False or data.get("headers") is False) and isinstance(rows, list):
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for r in rows if isinstance(r, list) for v in r):
                self.bad("`numbers: false` and `headers: false` need a matrix of numbers")
            elif not text(data.get("title")):
                self.bad("a matrix without numbers or headers needs a `title` that says what the colours mean")

    def choices(self, data):
        """Options and the text they rebuild: every {hole} of `text` has a value, every hole an
        option `sets` or a `many` group fills is in `text`."""
        if not text(data.get("text")):
            self.bad("`text` must hold the command or file, with {holes}")
        holes = set(re.findall(r"\{([A-Za-z_][\w-]*)\}", str(data.get("text") or "")))
        values = data.get("values") or {}
        if not isinstance(values, dict):
            self.bad("`values` must map each hole to its value when nothing is picked")
            values = {}
        for hole in sorted(holes - set(values)):
            self.bad(f"`text` has the hole {{{hole}}}, which `values` does not give")
        if data.get("file") is not None and not (text(data["file"]) and self.exists(data["file"])):
            self.bad(f"`file`: missing path {data['file']}")
        groups = data.get("groups")
        if not isinstance(groups, list) or not groups:
            self.bad("`groups` must list at least one group of options")
            return
        for index, group in enumerate(groups, 1):
            if not self.keys(f"group {index}", group, ("id", "label", "pick", "options"), ("form", "sep", "count", "bar")):
                continue
            where = f"group `{group['id']}`"
            if group["pick"] not in ("one", "many", "one-or-none"):
                self.bad(f"{where}: `pick` must be `one`, `many` or `one-or-none`")
            if group["pick"] == "many" and group.get("form") is not None:
                if group["id"] not in holes:
                    self.bad(f"{where}: its `form` fills the hole {{{group['id']}}}, which `text` does not have")
                if "{picked}" not in str(group["form"]):
                    self.bad(f"{where}: `form` must hold {{picked}}, where the picked labels go")
            elif group["pick"] != "many" and any(group.get(k) is not None for k in ("form", "sep")):
                self.bad(f"{where}: only a `many` group takes `form` and `sep`")
            options = group["options"]
            if not isinstance(options, list) or len(options) < 2:
                self.bad(f"{where}: `options` must list at least two entries")
                continue
            for n, option in enumerate(options, 1):
                if not self.keys(f"{where} option {n}", option, ("label",), ("text", "sets", "width", "tone", "fixed", "note")):
                    continue
                self.tone(f"{where} option {n}", option.get("tone"))
                if option.get("width") is not None and not (isinstance(option["width"], int) and option["width"] > 0):
                    self.bad(f"{where} option {n}: `width` must be a whole number above 0")
                sets = option.get("sets") or {}
                if not isinstance(sets, dict):
                    self.bad(f"{where} option {n}: `sets` must map holes to values")
                    continue
                for hole in sets:
                    if hole not in holes:
                        self.bad(f"{where} option {n}: `sets` names {{{hole}}}, which `text` does not have")
            if (group.get("bar") or group.get("count")) and not all(isinstance(o, dict) and o.get("width") for o in options):
                self.bad(f"{where}: `bar` and `count` need a `width` on every option")

    def media_block(self, data):
        if not text(data.get("caption")):
            self.bad("`caption` must say in words what the clip or picture shows")
        found = self.source("media", data.get("src"), IMAGES | VIDEOS)
        self.generated("media", data, [found] if found else [])


TONES = ("lead-1", "lead-2", "accent", "deep", "muted")

KINDS = {
    "flow": ("flow", ("steps",), ("title", "layout", "selected", "above", "below", "variants", "variants_label",
                                  "forward", "back", "ends", "turn", "centre", "centre_note", "play")),
    "states": ("states", ("states", "transitions"), ("title",)),
    "plot": ("plot", ("x",), ("y", "expr", "marks", "title", "param", "code")),
    "compare": ("compare", ("before", "after"), ("title", "note", "script", "inputs")),
    "tabs": ("tabs", ("tabs",), ("title",)),
    "cards": ("cards", (), ("cards", "title", "layout", "edge", "titles", "from", "filter", "clamp")),
    "cells": ("cells", (), ("groups", "legend", "cases", "selected", "steps", "run", "slider", "noise", "key", "title")),
    "status": ("status", ("items",), ("title", "modes", "legend", "layout", "labels")),
    "matrix": ("matrix", ("labels", "rows"), ("title", "mark", "columns", "tones", "shade", "numbers", "headers")),
    "choices": ("choices", ("text", "groups"), ("title", "values", "lang", "file", "file_note", "same", "note")),
    "media": ("media_block", ("src", "script", "caption"), ("inputs",)),
}


def check(source, exists, media, stale):
    """(problems, ids) for one block: what is wrong with it, and the ids of its parts (the steps
    of a flow, the states of a state picture), which a story's sections link to."""
    try:
        data = parse(source)
    except BlockError as error:
        return [str(error)], []
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        return [f"`kind` must be one of {', '.join(KINDS)}"], []
    method, required, optional = KINDS[data["kind"]]
    checker = Checker(exists, media, stale)
    checker.keys(f"a {data['kind']} block", data, ("kind", *required), optional)
    ids = getattr(checker, method)(data) or []
    return checker.problems, ids
