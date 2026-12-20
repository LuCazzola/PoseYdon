"""Move a GitHub issue to a work state: adds that state's label and removes the label of every
other state. States and their label strings are `[labels]` in meridian.toml."""

from __future__ import annotations

import argparse

from open_ticket import config, gh, issue_json, require_github

STATES = ["needs-triage", "needs-info", "ready-for-agent", "ready-for-human",
          "in-progress", "in-review", "changes-requested", "wontfix"]


def set_state(number: str, state: str, comment: str | None = None) -> str:
    require_github()
    n = number.lstrip("#")
    labels = {s: config().get("labels", {}).get(s, s) for s in STATES}
    current = {label["name"] for label in issue_json(n, "labels")["labels"]}
    stale = [labels[s] for s in STATES if s != state and labels[s] in current]
    gh("issue", "edit", n, "--add-label", labels[state], *[a for s in stale for a in ("--remove-label", s)])
    if comment:
        gh("issue", "comment", n, "--body", comment)
    return f"#{n} {state}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("number", help="issue number (#12 or 12)")
    p.add_argument("state", choices=STATES)
    p.add_argument("--comment", help="why it moved; required for needs-info, ready-for-human and wontfix")
    a = p.parse_args()
    if a.state in ("needs-info", "ready-for-human", "wontfix") and not a.comment:
        p.error(f"moving to {a.state} needs --comment: the question, the blocker, or the reason")
    print(set_state(a.number, a.state, a.comment))
