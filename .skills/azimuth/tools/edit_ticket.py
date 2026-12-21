"""Change a ticket's tier, text or paths, or record that an issue is verified and move it to the
work state the triage reached. Moving between an idea and an issue opens it in the new place and
closes it in the old one."""

from __future__ import annotations

import argparse
import re
import sys

from open_ticket import (IDEAS, ISSUE_TIERS, TIERS, append_row, existing_path, format_paths, gh,
                         is_issue, prio_label, issue_body, issue_json, open_idea, open_issue, parse_issue_body)
from close_ticket import close_ideas
from set_state import NEEDS_COMMENT, STATES, set_state


def edit_issue(number: str, tier: str | None, issue: str | None, where: list[str] | None,
               verified: str | None, repro: str | None, cause: str | None,
               state: str | None = None, comment: str | None = None) -> str:
    n = number.lstrip("#")
    data = issue_json(n, "body,labels,title")
    body = parse_issue_body(data["body"])
    changes = {"observed": issue, "where": where and format_paths(where), "repro": repro, "cause": cause}
    body.update({k: v for k, v in changes.items() if v is not None})
    if tier == "idea":
        cause_note = f" Suspected cause: {body['cause']}" if body["cause"] else ""
        tid = open_idea(f"{body['observed']}{cause_note} (was #{n}: {data['title']})", body["where"])
        gh("issue", "close", n, "--reason", "not planned", "--comment", f"Moved to ideas.md as `{tid}`.")
        return tid
    args = []
    if any(v is not None for v in changes.values()):
        args += ["--body", issue_body(**body)]
    if tier is not None:
        prios = {prio_label(t) for t in ISSUE_TIERS}
        stale = [label["name"] for label in data["labels"] if label["name"] in prios and label["name"] != prio_label(tier)]
        args += ["--add-label", prio_label(tier)] + [a for s in stale for a in ("--remove-label", s)]
    if verified is not None:
        gh("issue", "comment", n, "--body", f"**Verified:** {verified}")
    if args:
        gh("issue", "edit", n, *args)
    if verified is not None and state:
        set_state(n, state, comment)  # one state at a time: the move drops needs-triage
    elif verified is not None:
        print(f"#{n}: evidence recorded, work state unchanged; pass --state to move it", file=sys.stderr)
    return f"#{n}"


def edit_idea(tid: str, tier: str | None, issue: str | None, where: list[str] | None, approved: bool = False) -> str:
    lines = IDEAS.read_text().splitlines()
    row = next((i for i, l in enumerate(lines) if l.startswith(f"| `{tid}` |")), None)
    if row is None:
        raise SystemExit(f"no idea with ID: {tid}")
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[row])[1:-1]]  # cells stay escaped
    if where is not None:
        cells[2] = format_paths(where).replace("|", r"\|")
    if issue is not None:
        cells[3] = issue.replace("|", r"\|")
    if tier in ISSUE_TIERS:
        text = cells[3].replace(r"\|", "|")
        number = open_issue(tier, text, cells[2].replace(r"\|", "|"), extra=f"\n**From idea:** `{tid}`", approved=approved)
        close_ideas([tid])
        return number
    lines[row] = "| " + " | ".join(cells) + " |"
    IDEAS.write_text("\n".join(lines) + "\n")
    return tid


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tid", metavar="ID", help="idea ID, or issue number (#12 or 12)")
    p.add_argument("--tier", choices=TIERS)
    p.add_argument("--issue", help="replaces the issue's Observed text (an idea's whole text)")
    p.add_argument("--where", nargs="+", type=existing_path,
                   help="replaces every path, relative to the repo root or a source root")
    p.add_argument("--repro", help="issues only: replaces the Reproduce command(s)")
    p.add_argument("--cause", help="issues only: replaces the Suspected cause")
    p.add_argument("--verified", metavar="EVIDENCE",
                   help="issues only: comments the evidence (red test, command + output)")
    p.add_argument("--state", choices=[s for s in STATES if s not in ("needs-triage", "blocked")],
                   help="with --verified: the work state the triage reached; without it the issue keeps its state")
    p.add_argument("--comment", help=f"with --state: why, required for {', '.join(NEEDS_COMMENT)}")
    p.add_argument("--approved", action="store_true",
                   help="an idea raised to an issue: a person said yes (needed when `auto_file_issues` asks first)")
    a = p.parse_args()
    if all(v is None for v in (a.tier, a.issue, a.where, a.verified, a.repro, a.cause)):
        p.error("nothing to change: pass --tier, --issue, --where, --repro, --cause and/or --verified")
    if a.state and a.verified is None:
        p.error("--state goes with --verified; to move an issue without new evidence use set_state.py")
    if a.comment and not a.state:
        p.error("--comment goes with --state")
    if a.state in NEEDS_COMMENT and not a.comment:
        p.error(f"moving to {a.state} needs --comment: the question, the blocker, or the reason")
    if a.verified is not None and a.tier == "idea":
        p.error("--verified would be ignored: an issue moved to the ideas table is closed. Drop one of the two")
    if is_issue(a.tid):
        print(edit_issue(a.tid, a.tier, a.issue, a.where, a.verified, a.repro, a.cause, a.state, a.comment))
    elif any(v is not None for v in (a.verified, a.repro, a.cause)):
        p.error("--verified/--repro/--cause apply to issues only")
    else:
        print(edit_idea(a.tid, a.tier, a.issue, a.where, a.approved))
