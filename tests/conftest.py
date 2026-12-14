"""`--dataset <name>` picks the corpus the data tests probe.

A dataset `<name>` is its prepared corpus `data/<name>/`, its raw source
`data/_raw/<name>/` and its config `configs/data/<name>.yaml`.
"""

from __future__ import annotations


def pytest_addoption(parser):
    parser.addoption("--dataset", default="truebones", help="dataset under data/ to probe")


def pytest_terminal_summary(terminalreporter):
    """Say so when tests skipped for want of the FBX SDK: a green run then checked no FBX."""
    skipped = terminalreporter.stats.get("skipped", [])
    if any("FBX SDK" in str(report.longrepr) for report in skipped):
        terminalreporter.write_line(
            "NOTE: FBX tests were skipped (no FBX SDK here); this run checked "
            "no FBX file. `uv sync --group fbx` to check them.",
            yellow=True,
        )
