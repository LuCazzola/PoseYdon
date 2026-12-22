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


def scalar(text):
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [scalar(part.strip()) for part in inner.split(",")] if inner else []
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

    def flow(self, data):
        ids = self.parts("step", data.get("steps"), ("only",))
        if data.get("direction") not in (None, "right", "down"):
            self.bad("`direction` must be `right` or `down`")
        variants = data.get("variants") or []
        if not (isinstance(variants, list) and all(text(v) for v in variants)):
            self.bad("`variants` must be a list of names")
            variants = []
        for step in data.get("steps") or []:
            if isinstance(step, dict):
                for name in paths_of(step.get("only") or []):
                    if name not in variants:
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
        for axis in ("x", "y"):
            if self.keys(f"`{axis}`", data.get(axis), ("label", "min", "max")):
                if not (number(data[axis]["min"]) and number(data[axis]["max"]) and data[axis]["min"] < data[axis]["max"]):
                    self.bad(f"`{axis}`: `min` and `max` must be numbers, `min` below `max`")
        names = {"x"}
        param = data.get("param")
        if param is not None and self.keys("`param`", param, ("name", "min", "max"), ("label", "step", "value")):
            names.add(param["name"])
            if not all(number(param[k]) for k in ("min", "max", *(k for k in ("step", "value") if k in param))):
                self.bad("`param`: `min`, `max`, `step` and `value` must be numbers")
        expr = data.get("expr")
        if not text(expr):
            self.bad("`expr` must give y as an expression of x")
            return
        rest = expr.strip()
        while rest:
            match = EXPR_TOKEN.match(rest)
            if not match:
                self.bad(f"`expr`: cannot read `{rest[:12]}`")
                return
            token = match.group(1)
            if re.match(r"[A-Za-z_]", token) and token not in names | FUNCTIONS:
                self.bad(f"`expr` uses `{token}`: only x, the parameter and {', '.join(sorted(FUNCTIONS))} are known")
            rest = rest[match.end():].strip()
        self.code("plot", data)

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
            if not self.keys(f"`{side}`", pane, ("label",), ("image", "text")):
                continue
            if (pane.get("image") is None) == (pane.get("text") is None):
                self.bad(f"`{side}` takes one of `image` or `text`")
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
            if self.keys(f"tab {index}", tab, ("label", "text"), ("lang",)) and not text(tab["text"]):
                self.bad(f"tab {index}: `text` is empty")

    def media_block(self, data):
        if not text(data.get("caption")):
            self.bad("`caption` must say in words what the clip or picture shows")
        found = self.source("media", data.get("src"), IMAGES | VIDEOS)
        self.generated("media", data, [found] if found else [])


KINDS = {
    "flow": ("flow", ("steps",), ("title", "direction", "variants", "forward", "back")),
    "states": ("states", ("states", "transitions"), ("title",)),
    "plot": ("plot", ("x", "y", "expr"), ("title", "param", "code")),
    "compare": ("compare", ("before", "after"), ("title", "script", "inputs")),
    "tabs": ("tabs", ("tabs",), ("title",)),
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
