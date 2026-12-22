# Method: elephant-goldfish

You are the **elephant**. You keep the context of the whole task, and you write no code. **Goldfish** are subagents with no memory: each one starts fresh, knows only the brief you give it, and does one job. A goldfish cannot inherit your wrong assumption, because it never saw your reasoning. That is the point of the method.

The brief is the only channel. A goldfish gets the path of the brief and nothing else: no summary of your thinking, no hint of what you expect.

If this session cannot start subagents, say so in your record and use `.skills/pulsar/methods/lion.md`. A review in your own context is not a goldfish review.

## The model of each goldfish

You choose the model when you start a goldfish, by how hard its job is, and name it in the call: a hook of the runner refuses a subagent with no model, or with more effort than yours. You run on Opus 5.6 at high effort; a goldfish needs only as much as its brief leaves to it.

| The job | Model | Effort |
| --- | --- | --- |
| Mechanical: rename, move, reformat, the same edit in many files, a test copied from a pattern | `haiku` | `medium` |
| Ordinary: code and tests from a brief that leaves no design choice | `sonnet` | `medium` |
| Hard: concurrency, numerics, security, an algorithm, code where a subtle error passes the tests; and every readiness goldfish | `opus` | `high` |

Start every goldfish with the effort of its row. The names resolve to Haiku 5.5, Sonnet 5.6 and Opus 5.6.

A goldfish that leaves a gap gets the next model up in the next round, never the same one. Write the model you chose, and why, under "Decisions" in the brief.

## 1. Write the brief

Read the issue and the code it touches. Write `.pulsar-run/brief-<issue>.md` (git ignores that folder):

- **Goal**: one sentence, and the acceptance checks copied from the issue.
- **Changes**: each file, and what changes in it: the function, its signature, the data it takes and returns.
- **Tests**: each test to write, with what it asserts.
- **Out of scope**: what a reader might want to change and must leave alone.
- **Decisions**: each choice you made and its reason.

Done when the brief leaves no design choice to the implementer. "Update the parser" fails this bar. "Add `strict: bool = False` to `parse()` in `src/io/parser.py`; when true, an unknown key raises `KeyError`" passes it.

## 2. Readiness goldfish (read-only)

Start one goldfish. Its whole task: "Read `.pulsar-run/brief-<issue>.md` and the code it names. Change nothing. You are the engineer who must write this code now. List each place where you would have to decide something the brief does not say, or where the brief contradicts the code. Mark each: blocker, major or nit."

Fix every blocker and major in the brief. A changed brief gets a new readiness goldfish, not the same one: it now remembers the old brief. Two rounds at most; what is still open after that you decide yourself, as "Stuck" in the protocol says, and write under "Decisions".

## 3. Builder goldfish

Start one goldfish. Its whole task: "Implement `.pulsar-run/brief-<issue>.md` exactly. Write each test first and watch it fail. Follow `.skills/pulsar/RULES.md` and `.skills/azimuth/RULES.md` when it exists. Run the checks. Commit nothing. Report what you changed, each command you ran and its result, and anything in the brief you could not do as written."

A brief with parts that touch different files may go to several goldfish, one part each, one after another.

## 4. Review as the elephant

Read the diff against the brief, line by line. You know what the task needs; the goldfish knew only the brief.

- The diff does something the brief does not say: remove it, or amend the brief if the goldfish was right.
- The brief says something the diff does not do: that is a gap.
- A test was weakened or skipped: that is a gap.

For each gap, amend the brief and start a **new** builder goldfish with the amended brief and the current working copy. Three rounds at most, then "Stuck".

## 5. Finish

Run the checks yourself: a goldfish's report is a claim, not evidence. Commit, push and open the pull request. Put the brief's Goal, Changes and Decisions in the description, so the reviewer agent reads what was meant as well as what was done.

## Failed goldfish

A goldfish that times out, fails or returns nothing did no work. Start it again once. If it fails again, record that the step did not run. Never count a silent goldfish as "no findings".
