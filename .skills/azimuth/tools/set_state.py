"""Move a GitHub issue to a work state: adds that state's label and removes every other state
label it knows, under the repository's name, the default name and the state's own name. States
and their label strings are `[labels]` in azimuth.toml.

`blocked --blocked-by <m>` records which issue must close first; `--unblock` moves every
blocked issue whose blockers are all closed back into the queue."""

from __future__ import annotations

import argparse
import json
import re

from open_ticket import DEFAULT_LABELS, gh, issue_json, label, require_github

STATES = ["needs-triage", "needs-info", "ready-for-agent", "ready-for-human",
          "blocked", "in-progress", "in-review", "changes-requested", "wontfix"]
NEEDS_COMMENT = ("needs-info", "ready-for-human", "wontfix")  # the question, the blocker, or the reason


def state_labels() -> set[str]:
    """Every label that means a work state: the repository's names, the default names and the
    state names themselves. A stray one must not survive a move, or an issue shows two states."""
    return {label(s) for s in STATES} | {DEFAULT_LABELS.get(s, s) for s in STATES} | set(STATES)


def stray_labels(repo_labels: list[str]) -> list[str]:
    """Labels of the repository that mean a work state under a name this repository does not use."""
    used = {label(s) for s in STATES}
    return sorted(name for name in repo_labels if name in state_labels() - used)


BLOCKED_BY = re.compile(r"^Blocked by ((?:#\d+(?:, )?)+)\.(?: Was: ([a-z-]+)\.)?", re.M)
# Where a released issue goes: one that was ready or claimed is ready again; any other is evaluated again.
BACK_TO_READY = ("ready-for-agent", "in-progress")


def state_of(names: list[str]) -> str | None:
    """The work state a list of label names says, or None."""
    return next((s for s in STATES if label(s) in names), None)


def set_state(number: str, state: str, comment: str | None = None, blocked_by: list[str] | None = None) -> str:
    require_github()
    n = number.lstrip("#")
    current = [entry["name"] for entry in issue_json(n, "labels")["labels"]]
    stale = [name for name in current if name in state_labels() and name != label(state)]
    gh("issue", "edit", n, "--add-label", label(state), *[a for s in stale for a in ("--remove-label", s)])
    if blocked_by:
        was = state_of(current)
        note = "Blocked by " + ", ".join("#" + b.lstrip("#") for b in blocked_by) + "."
        note += f" Was: {was}." if was and was != "blocked" else ""
        comment = f"{note}\n\n{comment}" if comment else note
    if comment:
        gh("issue", "comment", n, "--body", comment)
    return f"#{n} {state}"


def unblock() -> list[str]:
    """Move each open blocked issue whose blockers are all closed out of `blocked`. The blockers
    and the state it had are read from the newest `Blocked by #<m>.` comment `set_state` wrote."""
    require_github()
    moved = []
    listed = gh("issue", "list", "--state", "open", "--label", label("blocked"), "--limit", "200", "--json", "number")
    for entry in json.loads(listed or "[]"):
        n = str(entry["number"])
        notes = [m for c in issue_json(n, "comments")["comments"] for m in BLOCKED_BY.finditer(c["body"])]
        if not notes:
            continue  # blocked by hand, with no blocker named: a person releases it
        blockers = re.findall(r"\d+", notes[-1].group(1))
        if any(issue_json(b, "state")["state"] != "CLOSED" for b in blockers):
            continue
        back = "ready-for-agent" if notes[-1].group(2) in BACK_TO_READY else "needs-triage"
        moved.append(set_state(n, back, "Unblocked: " + ", ".join(f"#{b}" for b in blockers) + " closed."))
    return moved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("number", nargs="?", help="issue number (#12 or 12)")
    p.add_argument("state", nargs="?", choices=STATES)
    p.add_argument("--stray", action="store_true",
                   help="list the repository's labels that mean a work state under a name it does not use")
    p.add_argument("--comment", help="why it moved; required for needs-info, ready-for-human and wontfix")
    p.add_argument("--blocked-by", nargs="+", metavar="ISSUE",
                   help="with `blocked`, required: the issue(s) that must close first (#12 or 12)")
    p.add_argument("--unblock", action="store_true",
                   help="move every blocked issue whose blockers are all closed back into the queue")
    a = p.parse_args()
    if a.stray:
        require_github()
        print("\n".join(stray_labels(gh("label", "list", "--limit", "500", "--json", "name", "--jq", ".[].name").splitlines())))
        raise SystemExit(0)
    if a.unblock:
        print("\n".join(unblock()))
        raise SystemExit(0)
    if not (a.number and a.state):
        p.error("give an issue number and a state")
    if a.state in NEEDS_COMMENT and not a.comment:
        p.error(f"moving to {a.state} needs --comment: the question, the blocker, or the reason")
    if (a.state == "blocked") != bool(a.blocked_by):
        p.error("`blocked` goes with --blocked-by <issue>, and --blocked-by only with `blocked`; "
                "what no issue can remove is ready-for-human")
    if any(not b.lstrip("#").isdigit() for b in a.blocked_by or []):
        p.error("--blocked-by takes issue numbers (#12 or 12)")
    print(set_state(a.number, a.state, a.comment, a.blocked_by))
