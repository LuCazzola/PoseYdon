"""Compare the size of the tests with the size of the other code, in lines that are not blank.
Run alone it prints both numbers. check.py prints `warning()` after the checks: a signal that
fails nothing. `max_test_ratio` under `[checks]` in azimuth.toml is the limit; 0 switches it off.

It counts the source files that git tracks. It leaves out data, markup, documentation, copied
and generated files, and folders whose name starts with a dot. A file or folder that
.gitattributes marks as linguist-generated or linguist-vendored is left out too."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

AZIMUTH = Path(__file__).resolve().parents[1]
REPO = AZIMUTH.parents[1]  # the folder is <repo>/.skills/azimuth
DEFAULT_LIMIT = 0.5

CODE = set("""py pyx js mjs cjs jsx ts mts cts tsx vue svelte go rs java kt kts scala groovy c h cc cpp cxx hh hpp
    hxx cu cuh m mm cs fs vb rb php swift dart lua ex exs erl hs ml mli clj cljs jl r pl pm sh bash zsh bats ps1
    zig nim""".split())
LEFT_OUT = re.compile(
    r"^docs?/|(^|/)\.[^/]+/"
    r"|(^|/)(vendor|third[_-]party|node_modules|dist|generated|__generated__|fixtures|testdata|__snapshots__)/"
    r"|\.min\.\w+$|_pb2(_grpc)?\.py$|\.pb\.\w+$|[._]g(enerated)?\.\w+$", re.I)
GENERATED = re.compile(rb"@generated|code generated .*do not edit", re.I)
TEST_FOLDER = re.compile(r"(^|/)((?i:([^/]+[._-])?(unit)?tests?|__tests__|spec|e2e)|[^/]*[a-z0-9]Tests?)/")
TEST_NAME = re.compile(r"^(tests|conftest)$|^test[_-]|[._-](tests?|spec|cy|e2e)$|[a-z0-9]Tests?$")
RUST_TESTS = re.compile(rb"^#\[cfg\(test\)\]\s*(#\[.*\]\s*)*mod \w+ *\{", re.M)  # by custom the end of the file


def limit() -> float:
    with (AZIMUTH / "azimuth.toml").open("rb") as f:
        return float(tomllib.load(f).get("checks", {}).get("max_test_ratio", DEFAULT_LIMIT))


def git(*args: str, stdin: str = "") -> list[str]:
    out = subprocess.run(["git", *args], cwd=REPO, input=stdin, capture_output=True, text=True)
    return out.stdout.split("\0")[:-1] if out.returncode == 0 else []


def source_files() -> list[str]:
    names = [n for n in dict.fromkeys(git("ls-files", "-z"))
             if n.rpartition(".")[2].lower() in CODE and not LEFT_OUT.search(n)]
    marks = git("check-attr", "-z", "--stdin", "linguist-generated", "linguist-vendored", stdin="\0".join(names))
    marked = {name for name, value in zip(marks[::3], marks[2::3]) if value in ("set", "true")}
    return [n for n in names if n not in marked]


def is_test(name: str) -> bool:
    return bool(TEST_FOLDER.search(name) or TEST_NAME.search(Path(name).stem))


def lines(text: bytes) -> int:
    return sum(1 for line in text.splitlines() if line.strip())


def count() -> tuple[int, dict[str, int]]:
    """The lines of the code, and the lines of each test file."""
    code, tests = 0, {}
    for name in source_files():
        path = REPO / name
        if path.is_symlink() or not path.is_file():
            continue
        text = path.read_bytes()
        if GENERATED.search(text[:1000]):
            continue
        if is_test(name):
            tests[name] = lines(text)
        elif name.endswith(".rs") and (inline := RUST_TESTS.search(text)):
            code += lines(text[:inline.start()])
            tests[name] = lines(text[inline.start():])
        else:
            code += lines(text)
    return code, tests


def warning() -> str:
    """What to tell the person or agent who ran the checks; empty when the tests are under the limit."""
    most = limit()
    if most <= 0:
        return ""
    code, tests = count()
    total = sum(tests.values())
    if not code or total <= most * code:
        return ""
    largest = sorted(tests, key=tests.get, reverse=True)[:3]
    return (f"azimuth: warning: the tests have {total / code:.2f} times as many lines as the code "
            f"({total} against {code}); the limit is {most:g}. No check fails for this.\n"
            f"  Largest: {', '.join(f'{name} ({tests[name]})' for name in largest)}\n"
            "  Join or remove a test that catches no mistake that another test does not catch. "
            "Never delete a good test to reach the number.")


if __name__ == "__main__":
    code, tests = count()
    print(f"code: {code} lines, tests: {sum(tests.values())} lines in {len(tests)} files")
    print(warning() or "under the limit, or the limit is off")
