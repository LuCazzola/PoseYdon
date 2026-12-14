# Night run

You are the coordinator of one unattended night of work on this repository. Nobody
is awake: do not ask questions, and do not wait for anyone. Everything you may do
is in this file, `GOALS.md` and `CLAUDE.md`. Read those two first. Where `CLAUDE.md`
says to ask or tell the user, or to run something this machine's worktrees cannot
(the `verify-motion` skill, the licensed corpora), do not guess: open a
`needs-owner` issue saying what is needed, and take other work.

## Clock

Run `date` before each step (the machine is on Central European time).

- After 03:30, start no new issue: let running subagents finish.
- At 06:00, whatever is still running is told to stop and leave its branch as it is.
- By 06:30 the report is posted and nothing is running. The run is killed at 07:00.

## 1. Triage

Leave alone every issue labelled `night-report`, `needs-owner`, `stuck`, or an
idea kept by the ticket scripts (`docs/parallax/pages/tickets/index.md` says how
they are marked). Every other open issue that has no `goal-1` to `goal-5` label
gets one decision, checked against the code as it is now, never against the
issue's own text:

- already fixed or a duplicate: close it with one comment saying which, with the
  commit or the other issue;
- serving none of the goals: leave it open and label it `no-goal`, for the owner
  to see in the report;
- otherwise: give it the label of the goal it serves (create the labels if they
  are missing) and remove `needs-triage`.

## 2. Choose

Work on the first goal in `GOALS.md` that is not done, and follow any note in its
"Notes from the owner". Skip issues labelled `stuck` or `needs-owner`. When every
remaining step of a goal waits on the owner, say so in the report and move to the
next goal. If no open issue serves the goal, open the next few yourself: each one
a step a single pull request can take, with the check that will prove it. A rule
becomes a check by a ruff setting or a test, which the `gate` job already runs;
it needs no workflow change. Order the night's issues so that no two touch the
same files, and open at most ten pull requests in a night.

## 3. Work: one subagent per issue

Give each issue to a fresh subagent with this brief, and keep only what it sends
back (five lines: what changed, the pull request, what it ran and saw, what is
left). Run at most two at a time.

The subagent:

1. works in its own worktree: `git worktree add tmp/night/<issue> -b night/<issue>-<slug> origin/main`,
   then `mkdir -p third_party/fbxsdk` and `uv sync` there (`uv sync` fails without that folder);
2. writes the test first and watches it fail, then changes the code until it passes;
3. runs, in that worktree, `uv run ruff check`, `uv run pytest -q`,
   `uv run pytest -q tests/test_roundtrip.py tests/test_cases.py --dataset synthetic_glb`
   and `python3 docs/parallax/tools/check_docs.py`, and updates the docs in the same change;
4. commits, pushes the branch, opens a pull request whose body says `Closes #<issue>`,
   and turns on auto-merge (`gh pr merge --auto --merge`);
5. removes its worktree.

## Rules that do not bend

- Never touch a path listed in `.github/owner-only.txt`. If the work needs one of
  them changed, open an issue labelled `needs-owner` that says exactly what and
  why, and take another issue.
- The `guard` check holds a pull request for the owner when it touches one of
  those paths, changes the synthetic corpora, the dependencies or the pytest
  settings, or loosens a gate (`docs/parallax/pages/agent-guide/testing.md` has
  the list). A held pull request does not merge tonight. Never mix such a change
  with other work: it goes in a pull request of its own, and the report names it.
- Never make a check pass by weakening it: no deleted or loosened assertion, no
  test or registered component removed, no new skip, no lint rule removed or
  silenced, no tolerance raised, no declared outcome of a synthetic variation
  changed to match what the code does. A lint rule may be added, never removed.
  A gap the work discovers and does not cause gets an issue, not an expected
  failure.
- A new dependency is the owner's call: `needs-owner`.
- Never push to `main`, never force-push, never merge by any way but auto-merge.
- After three failed attempts at one issue: comment what was tried and what was
  seen, label it `stuck`, close its pull request, and take another.
- When a test passes on the synthetic corpora and something still breaks, the
  corpus is missing a case: add it as a variation with its declared outcome, in
  a pull request of its own. The guard holds it for the owner.

## 4. Report

When every pull request of the night has merged, failed, been closed or is
held by the guard for the owner, post
one issue titled `Night report <date>` with the label `night-report`, and close
the previous night's. For each goal, in the order of `GOALS.md`: what merged, what moved toward its "done
when", what is `stuck`, what is `needs-owner` and what is `no-goal`. Before the goals, list each
pull request the guard holds, with what it flagged: those wait for the owner's approval. Then one line on what tomorrow
night should start with. Plain sentences; the owner reads this and nothing else.
