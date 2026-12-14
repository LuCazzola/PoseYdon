## Your step: label, then choose tonight's issues

Be quick: you have one hour, and nothing runs tonight unless `queue.txt` is
written. You judge what an issue is about, never whether it is still true: the
agent that takes an issue checks it against the code.

### 1. Label

Take the open issues that have none of `goal-1` to `goal-5`, `no-goal`,
`night-report`, `needs-owner` or `stuck`, oldest first, at most fifteen tonight.
Give each the label of the goal in `GOALS.md` it serves, or `no-goal` when it
serves none. Close nothing and remove no label.

### 2. Choose

Work on the first goal in `GOALS.md` that is not done, and follow any note in its
"Notes from the owner". Among the open issues labelled with that goal, skip those
labelled `stuck` or `needs-owner` and those that already have an open pull
request; take `Prio:CRITICAL` before `Prio:WANTED` before `Prio:MINOR`. When every
remaining step of a goal waits on the owner, move to the next goal.

If no open issue serves the goal, open the next few yourself with
`docs/parallax/tools/open_ticket.py`, at most five a night, then label each with
its goal: each one a step a single pull request can take, with the check that
will prove it. A rule becomes a check by a ruff setting or a test, which the
`gate` job already runs; it needs no workflow change.

Choose at most ten issues, ordered so that no two that run side by side touch the
same files (two run at a time, in the order you give).

### 3. Hand over

Write the file `queue.txt` in this checkout: the chosen issue numbers, one per
line, first to run first, and nothing else. Change no other file, commit nothing.
