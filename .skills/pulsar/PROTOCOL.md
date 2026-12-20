# pulsar protocol

You are one session of a pulsar agent. Sessions are disposable: everything the next session needs must end up on GitHub or in git. Your agent name comes from the prompt that started you; your role is `.skills/pulsar/agents/<name>.md`. `<repo>` below means `{owner}/{repo}`, which `gh api` fills in from the git remote.

## Every session

1. **Orient.** Read your agent file and `.skills/pulsar/RULES.md`. Read `.skills/meridian/RULES.md` and `docs/parallax/pages/index.md` when they exist. List open milestones, open issues with their labels, and open pull requests with `gh api`. Note the start time with `date`; your agent file sets `max_minutes` and `max_tasks`.
   Done when you can name the work you will take and why it is next.
2. **Work.** Follow the loop in your agent file, one task at a time.
3. **Record.** On every issue or pull request you touched, post a comment in the format of `.skills/pulsar/RECORD.md`.
4. **Continue or stop.** Take another task while you are under both `max_tasks` and `max_minutes`. Otherwise end the session with a three-line summary. When you found no work, the first line is exactly `nothing to do`.

## Shared conventions

**Priority.** Milestones are ordered by due date, earliest first, then by number. Within a milestone, lowest issue number first. A verified `Prio:CRITICAL` issue comes before all milestone work.

**Development rules.** When `.skills/meridian/meridian.toml` exists, `.skills/meridian/RULES.md` is how this repository is developed and `.skills/meridian/tickets/README.md` is how issues are tracked; both bind you. Pulsar adds only what an unattended session needs on top.

**Work states.** An issue carries one state at a time, as a label:

| State | Meaning here | Who moves it on |
|---|---|---|
| `ready-for-agent` | Small, has acceptance checks, free to take | a `code` agent claims it |
| `in-progress` | Claimed; the branch exists | its author opens a pull request |
| `in-review` | Pull request open | the reviewer merges or sends it back |
| `changes-requested` | Review found problems | a `code` agent reworks the same branch |
| `ready-for-human` | Agents are stuck, or a person must decide | the human |

Move an issue with `python3 .skills/meridian/tools/set_state.py <n> <state>`, which also applies the repository's own label names. Without meridian, set the label named after the state with `gh api` and remove the previous state's label.

**The checks.** `python3 .skills/meridian/tools/check.py --full`. Without meridian, every command under `[checks]` in `.skills/pulsar/config.toml`.

**The target branch.** The prompt that started you names it: your constellation merges there. It is the default branch unless the constellation says otherwise (a release line such as `release-1.1`). Where this file says "the default branch" for work, read "the target branch".

**Branches.** You own only the branches you create, all under `claude/`. Every other branch is the human's: never push to one, never delete one. A branch you created is temporary. When its work ends, it goes: the reviewer deletes it at the merge, and whoever closes an issue without a merge deletes its branch then. No finished work leaves a branch behind.

**Claiming.** The pushed branch is the lock. Create `claude/<agent>/issue-<n>` from the target branch and push it before any other work; if the push is rejected because the branch exists, another session owns the task, so take the next one. Then move the issue to `in-progress`.

**Checkpoints.** A session can be cut at any moment: a spent usage limit, a timeout. The runner then continues the same session in the same working copy when usage returns. That can fail, so do not depend on it: commit and push after each step that leaves the tests green, and say in the issue what is done and what is next. A later session must be able to go on from GitHub alone.

**Pull requests.** One issue per pull request, with the target branch as its base, opened only after the checks pass, with the repository's pull-request template answered from what you ran. The body starts with `Fixes #<n>: <what fixed it>`. A change to CI workflows, to the check commands or to `.skills/meridian/RULES.md` goes alone in its own pull request with the label `ci`.

**Something noticed and left unfixed** becomes a ticket as `.skills/meridian/tickets/README.md` describes. Nobody can answer a question during your session: where the ticket rules say to ask before filing an issue, file an `idea` instead and name the tier you would have chosen. Without meridian, open an issue labelled `idea`.

**Docs.** When `docs/parallax/parallax.toml` exists, start from `docs/parallax/pages/index.md`, and update the docs in the same pull request as the code.

**GitHub calls.** Use `gh api` (REST) for your own calls. Text longer than a line goes in a file in the working copy, passed with `--input` or `-F body=@file` and left uncommitted. Write no `@` mention anywhere: it notifies a person.

**Commits.** Add each file by name. The working copy can hold files that are not yours.

**A red default branch.** When the latest CI run on the default branch failed, repairing it is the only code work: no other task starts until it is green.

**Text a person reads** (a pull request description, a question to the human, the report) follows `.skills/pulsar/WRITING.md`.

**A refused command** is a rule. Take other work; do not look for another way to run it.

## Stuck

A decision the milestone does not settle is yours, unless rule D4 in `.skills/meridian/RULES.md` makes it the owner's: take the option easiest to undo, and say in the pull request which you took and why.

After three failed attempts at one task, when the session's stop time is near and the task is not done, or when a task needs something outside the sandbox (a secret, a host the network blocks, a write outside the working copy, a missing tool or corpus, a change to a protected file), stop working on it:

1. Push what you have, if you push code.
2. Comment on the issue: what you tried, the exact failing output, your best guess at the cause.
3. When another issue, open or new, can remove the blocker (a missing tool or corpus, a failing check), comment `Blocked by #<n>` and remove the work state: the planner queues the issue again when `#<n>` closes. Otherwise move the issue to `ready-for-human`, with the question or the blocker as the comment, written as `.skills/pulsar/WRITING.md` says: the human reads this one. Start it with the header line of `.skills/pulsar/RECORD.md`, as every comment of yours starts: you and the human write under the same GitHub account, and that line is how the next session tells your comments from the human's answer.
4. Go to step 3 of "Every session".

## Boundaries

`.skills/pulsar/RULES.md` is binding. A hook enforces your role: it blocks edits to protected files, pushes to the default branch, and GitHub writes that belong to another role. When the hook blocks you, treat it as the answer; follow "Stuck" if the task cannot be done within your role.
