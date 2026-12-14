## Your step: the morning report

The night's work is over. Change no file and open no pull request. Read tonight's
pull requests (branches named `night/<issue>`, or `night/repair` on a night that mended a red `main`) and issues from GitHub, then post
one issue titled `Night report <date>` with the label `night-report`, and close
the previous night's report. Write the report to the file `night-report.md` in
this checkout, then post it with
`gh issue create --title "Night report <date>" --label night-report --body-file night-report.md`.

First, each pull request the guard holds, with what it flagged: those wait for
the owner's approval. Then, for each goal in the order of `GOALS.md`: what merged,
what moved toward its "done when", what is `stuck`, what is `needs-owner` and what
is `no-goal`. Then one line on what tomorrow night should start with. Plain
sentences; the owner reads this and nothing else.
