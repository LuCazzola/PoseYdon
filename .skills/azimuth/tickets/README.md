# Tickets

A ticket is a bug, loose end or idea that was noticed but not acted on.

- **Issues** (bugs and loose ends) live in GitHub Issues, labelled by priority tier. Work is taken
  in this order:
    - `Prio:CRITICAL`: breaks a run, or may harm people, systems or data.
    - `Prio:HIGH`: to be solved first, though it breaks nothing.
    - `Prio:WANTED`: relevant features worth doing, but not urgent.
    - `Prio:MINOR`: small, cheap fixes: stale references, noisy logs, cosmetic gaps.
- **Ideas** (proposed changes and things worth investigating; nothing is broken yet) live in the
  [Ideas](ideas.md) table, in the repository, so they are reviewed in the same pull request as
  the code they concern.

Open, edit and close tickets only with these scripts, run where `gh` is logged in:

```bash
python3 .skills/azimuth/tools/open_ticket.py <critical|high|wanted|minor|idea> "<issue>" <path> [<path> ...] \
    [--title "<title>"] [--repro "<command>"] [--cause "<guess>"] [--new] [--approved]
python3 .skills/azimuth/tools/edit_ticket.py <ID|#N> [--tier <tier>] [--issue "<issue>"] [--where <path> ...] \
    [--repro "<command>"] [--cause "<guess>"] [--verified "<evidence>" [--state <state>] [--comment "<why>"]]
python3 .skills/azimuth/tools/close_ticket.py <ID|#N> [...] [--reason completed] [--comment "<why>"]  # --comment required for issues
python3 .skills/azimuth/tools/set_state.py <#N> <state> [--comment "<why>"]
python3 .skills/azimuth/tools/set_state.py <#N> blocked --blocked-by <#M> [<#M> ...]
python3 .skills/azimuth/tools/set_state.py --unblock    # release what no longer waits
```

- An idea gets a 4-character ID (`grep <ID> .skills/azimuth/tickets/ideas.md`), an issue a number
  (`gh issue view <N>`).
- An issue keeps apart what was **Observed** (`<issue>`: facts only), how to **Reproduce** it
  (`--repro`: a command) and the **Suspected cause** (`--cause`), because the guessed cause is
  the part most often wrong.
- `open_ticket.py` publishes no issue unasked when `[tickets] auto_file_issues` says to ask first
  (the default on a repository that is not private). It stops and says so. Show the draft to a
  person and pass `--approved` after a yes; with nobody to ask, file an idea and name the tier.
- `open_ticket.py` opens no duplicate: when an open issue has a similar title or the same error
  text, it stops and names that issue. Comment there with what is new, or pass `--new` when the
  issue is a different one.
- A fix closes its issue through `Fixes #N: <what fixed it>` in the commit message or pull
  request, one line per issue. `close_ticket.py` is for issues that turn out wrong or not
  planned: it closes them as `not planned` and needs `--comment` saying why. `--reason completed`
  is for an issue that was fixed without such a line.
- The goal an issue serves is said by its **milestone**, and by nothing else. No label repeats
  a milestone: two places for one fact drift apart.
- Moving a ticket between an idea and an issue (`--tier`) opens it in the new place and closes
  it in the old one.

## Work states

An issue carries one work state at a time, as a label. Change a state only with `set_state.py`,
never with `gh issue edit` or by hand: it adds the new label and removes every other state label
it knows, so no issue shows two states. A state has one label in a repository;
`set_state.py --stray` lists labels that mean a state under another name. The label strings are `[labels]` in `.skills/azimuth/azimuth.toml`; by default a
state's label is its name, except `ready-for-human`, whose label is `needs-human`.

| State | Meaning | Leaves it when |
|---|---|---|
| `needs-triage` | Not yet reproduced or evaluated. Every new issue starts here. | Evidence exists (a failing test, or a command and its output) and the triage reached a state: `edit_ticket.py --verified "<evidence>" --state <state>` |
| `needs-info` | Waiting on whoever reported it | The question on the issue is answered |
| `ready-for-agent` | Fully specified, with acceptance checks; an agent may take it | Someone claims it |
| `ready-for-human` | Needs what only a person can give: an account, a payment, a licence, a new dependency, hardware, a decision that is theirs | The person acts and says so on the issue |
| `blocked` | Waits for another issue to close: a missing tool, missing data, a failing check | Every blocker is closed: `set_state.py --unblock` moves it to `ready-for-agent` if it was ready or claimed, else to `needs-triage` |
| `in-progress` | Claimed; a branch exists | Its pull request opens |
| `in-review` | Pull request open | It merges, or review sends it back |
| `changes-requested` | Review found problems | The same branch is reworked |
| `wontfix` | Will not be actioned | — |

An issue that waits for another issue is `blocked`, never `ready-for-human`: a person is asked only
for what only a person can give. `set_state.py <#N> blocked --blocked-by <#M>` writes the comment
`Blocked by #M.` that `--unblock` reads later.

An issue is `ready-for-agent` only when it states **acceptance checks**: commands or observable
results that someone who did not write the code can verify.

> **Leads, not facts.** Each ticket is what was believed when it was written. It may be stale,
> already fixed, or wrong about the cause. Before acting on one, check it against the code, and
> fix the ticket if it disagrees.
