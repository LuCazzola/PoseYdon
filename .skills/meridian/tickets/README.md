# Tickets

A ticket is a bug, loose end or idea that was noticed but not acted on.

- **Issues** (bugs and loose ends) live in GitHub Issues, labelled by priority tier:
    - `Prio:CRITICAL`: breaks a run, or may harm people, systems or data.
    - `Prio:WANTED`: relevant features worth doing, but not urgent.
    - `Prio:MINOR`: small, cheap fixes: stale references, noisy logs, cosmetic gaps.
- **Ideas** (proposed changes and things worth investigating; nothing is broken yet) live in the
  [Ideas](ideas.md) table, in the repository, so they are reviewed in the same pull request as
  the code they concern.

Open, edit and close tickets only with these scripts, run where `gh` is logged in:

```bash
python3 .skills/meridian/tools/open_ticket.py <critical|wanted|minor|idea> "<issue>" <path> [<path> ...] \
    [--title "<title>"] [--repro "<command>"] [--cause "<guess>"]
python3 .skills/meridian/tools/edit_ticket.py <ID|#N> [--tier <tier>] [--issue "<issue>"] [--where <path> ...] \
    [--repro "<command>"] [--cause "<guess>"] [--verified "<evidence>"]
python3 .skills/meridian/tools/close_ticket.py <ID|#N> [...] [--reason "not planned"] [--comment "<why>"]  # --comment required for issues
python3 .skills/meridian/tools/set_state.py <#N> <state> [--comment "<why>"]
```

- An idea gets a 4-character ID (`grep <ID> .skills/meridian/tickets/ideas.md`), an issue a number
  (`gh issue view <N>`).
- An issue keeps apart what was **Observed** (`<issue>`: facts only), how to **Reproduce** it
  (`--repro`: a command) and the **Suspected cause** (`--cause`), because the guessed cause is
  the part most often wrong.
- A fix closes its issue through `Fixes #N: <what fixed it>` in the commit message or pull
  request, one line per issue. `close_ticket.py` is for issues that turn out wrong or not
  planned, and needs `--comment` saying why.
- Moving a ticket between an idea and an issue (`--tier`) opens it in the new place and closes
  it in the old one.

## Work states

An issue carries one work state at a time, as a label. `set_state.py` adds the new one and
removes the others. The label strings are `[labels]` in `.skills/meridian/meridian.toml`.

| State | Meaning | Leaves it when |
|---|---|---|
| `needs-triage` | Not yet reproduced or evaluated. Every new issue starts here. | Evidence exists (`edit_ticket.py --verified`): a failing test, or a command and its output |
| `needs-info` | Waiting on whoever reported it | The question on the issue is answered |
| `ready-for-agent` | Fully specified, with acceptance checks; an agent may take it | Someone claims it |
| `ready-for-human` | Needs a person: a decision, a secret, hardware | The person acts and says so on the issue |
| `in-progress` | Claimed; a branch exists | Its pull request opens |
| `in-review` | Pull request open | It merges, or review sends it back |
| `changes-requested` | Review found problems | The same branch is reworked |
| `wontfix` | Will not be actioned | — |

An issue is `ready-for-agent` only when it states **acceptance checks**: commands or observable
results that someone who did not write the code can verify.

> **Leads, not facts.** Each ticket is what was believed when it was written. It may be stale,
> already fixed, or wrong about the cause. Before acting on one, check it against the code, and
> fix the ticket if it disagrees.
