"""The verifier's report: one `Check` per finding, a verdict, `report.json` and `report.txt`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class Status(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ALLOWED = "ALLOWED"
    NOT_RUN = "NOT RUN"


class Evidence(Enum):
    """What a line rests on; `pipeline` is never proof alone; `driven` is a probe the verifier made."""

    INDEPENDENT = "independent"
    DERIVED = "derived"
    PIPELINE = "pipeline"
    DRIVEN = "driven"


@dataclass
class Check:
    id: str
    status: Status
    # None on a NOT RUN line that compared nothing: no evidence to label
    evidence: Evidence | None
    value: float | None = None
    limit: float | None = None
    where: dict = field(default_factory=dict)
    note: str = ""
    # reported with its status, never part of the verdict (C6: Blender's FBX reader is not the truth)
    side: bool = False


@dataclass
class Report:
    run: dict
    checks: list[Check] = field(default_factory=list)

    @property
    def verdict(self) -> Status:
        """FAIL if any check failed, NOT RUN if none failed but one did not run,
        ALLOWED if every pass leans on an allowance somewhere, else PASS."""
        seen = {c.status for c in self.checks if not c.side}
        for status in (Status.FAIL, Status.NOT_RUN, Status.ALLOWED):
            if status in seen:
                return status
        return Status.PASS if seen else Status.NOT_RUN

    @property
    def exit_code(self) -> int:
        return 0 if self.verdict in (Status.PASS, Status.ALLOWED) else 1

    def text(self) -> str:
        lines = [f"verdict: {self.verdict.value}", *(f"{k}: {v}" for k, v in self.run.items() if k != "sha256")]
        for c in self.checks:
            measured = "" if c.value is None else f" value={c.value:.4g} limit={c.limit}"
            where = _plain(c.where)
            label = "" if c.evidence is None else f" [{c.evidence.value}]"
            lines.append(f"{c.status.value:8} {c.id}{label}{' (side, not judged)' if c.side else ''}{measured} {where or ''} {c.note}".rstrip())
        return "\n".join(lines) + "\n"

    def summary(self) -> str:
        """The console's view: one short line per check, the note only where a line is not PASS.
        `report.txt` holds every `where` and note."""
        lines = [f"{k}: {v}" for k, v in self.run.items() if k in ("corpus", "not_applicable", "vendor_disagreement")]
        for c in self.checks:
            at = f" {c.where['file']}" if c.where.get("file") else ""
            measured = "" if c.value is None else f" {c.value:.3g}" + ("" if c.limit is None else f" (limit {c.limit:.3g})")
            label = "" if c.evidence is None else f" [{c.evidence.value}]"
            note = "" if c.status is Status.PASS or not c.note else f": {c.note}"
            lines.append(f"{c.status.value:8} {c.id}{at}{label}{' (side, not judged)' if c.side else ''}{measured}{note}")
        return "\n".join(lines) + "\n"

    def write(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        body = {"verdict": self.verdict.value, "run": self.run,
                "checks": [{**asdict(c), "status": c.status.value, "evidence": c.evidence and c.evidence.value} for c in self.checks]}
        (directory / "report.json").write_text(json.dumps(body, indent=2, default=str))
        (directory / "report.txt").write_text(self.text())


def _plain(value):
    """numpy scalars as Python numbers, at any depth, so the text reads `1e-07` and not `np.float64(1e-07)`."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value.item() if isinstance(value, np.generic) else value


def not_applicable(run: dict, text: str) -> None:
    """List a check that cannot apply to this input, with its reason, in ``run["not_applicable"]``."""
    run["not_applicable"] = f"{run['not_applicable']}; {text}" if "not_applicable" in run else text


def apply_allowances(report: Report, table: dict) -> Report:
    """Turn a FAIL inside the owner's budget into ALLOWED; an entry's ``joint`` and ``file`` must equal the
    line's `where` values. ``table`` is `allowances.yaml`:
    ``{rig: {clip: [{check, joint, budget, reason}]}}``, empty today, so nothing changes."""
    entries = table.get(report.run.get("rig"), {}).get(report.run.get("action"), []) or []
    if any(e["check"] == "C2a" for e in entries):
        raise ValueError("C2a takes no allowances")
    for c in report.checks:
        if c.status is Status.FAIL and c.value is not None and any(
            e["check"] == c.id and c.value <= e["budget"]
            and all(c.where.get(k) == e[k] for k in ("joint", "file") if e.get(k) is not None) for e in entries
        ):
            c.status = Status.ALLOWED
    return report
