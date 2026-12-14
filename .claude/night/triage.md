## Your step: triage, then choose tonight's issues

### 1. Triage

Leave alone every issue labelled `night-report`, `needs-owner`, `stuck`, or an
idea kept by the ticket scripts (`docs/parallax/pages/tickets/index.md` says how
they are marked). Every other open issue that has no `goal-1` to `goal-5` label
gets one decision, checked against the code as it is now, never against the
issue's own text:

- already fixed or a duplicate: close it with one comment saying which, with the
  commit or the other issue;
- serving none of the goals: leave it open and label it `no-goal`, for the owner
  to see in the report;
- otherwise: give it the label of the goal it serves and remove `needs-triage`.

### 2. Choose

Work on the first goal in `GOALS.md` that is not done, and follow any note in its
"Notes from the owner". Skip issues labelled `stuck` or `needs-owner`, and issues
that already have an open pull request. When every remaining step of a goal waits
on the owner, move to the next goal. If no open issue serves the goal, open the
next few yourself: each one a step a single pull request can take, with the check
that will prove it. A rule becomes a check by a ruff setting or a test, which the
`gate` job already runs; it needs no workflow change.

Choose at most ten issues, ordered so that no two that run side by side touch the
same files (two run at a time, in the order you give).

### 3. Hand over

Write the file `queue.txt` in this checkout: the chosen issue numbers, one per
line, first to run first, and nothing else. Change no other file, commit nothing.
