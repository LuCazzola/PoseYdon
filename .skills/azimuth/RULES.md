# Rules

How this repository is developed. Every rule says what enforces it, strongest first:

1. **Lint**: a named rule in the linter's config, with its reason beside it.
2. **Test**: an architecture test.
3. **Hook / CI**: a check that must pass.
4. **Review question**: a line of the pull-request template the author answers.
5. **Judgement**: nothing enforces it. It is still the rule; nobody should take it for a guarantee.

Change this file through `/azimuth:rule`. A rule moves up the list when something is built to enforce it.

## Testing

| ID | Rule | Why | Enforced by |
|---|---|---|---|
| T1 | Red before green, one slice at a time: write the failing test, then only enough code to pass it. | The test is proven able to fail, and the code stays the size of the requirement. | Judgement: the final diff does not show whether the test was written and run red before the code. |
| T2 | A test is never edited to make it pass. A test changes only when the requirement does, and the pull request says which requirement. | An edited test hides the regression it was there to catch. | Review question; the pulsar reviewer compares the checks before and after (pulsar rule 7) |
| T3 | Test behaviour through the public interface: what a caller observes, never private fields, call counts or log lines. | Such a test survives a refactor that leaves behaviour unchanged. | Judgement: which field is private and which call count matters is a reading of intent, not a pattern. |
| T4 | Expected values come from an independent source (a known-good literal, a worked example, the spec), never recomputed the way the code does. Break the code and watch the test go red before relying on it; a test that cannot go red gets deleted. | A test that cannot fail proves nothing. | Judgement: a check would need to know how the code computes a value to see it recomputed in the test. |
| T5 | A test file must earn its place: it is one of the kinds listed below. Write macro tests, and few of them: before adding a test, check whether an existing macro test can assert it in a line or two; a new one is one function. | Every test is run and maintained forever, and a red macro test already says a bug exists; finding which function causes it is debugging, not a test per fix, edge case or helper. | Judgement: a test file's kind, and whether an existing macro test could hold its assertion, is a reading of what it asserts. |
| T6 | Verify end to end before calling something done, and report what was observed: which machine, which dataset, which rigs. | Compiling is not working, and a pass proves only what ran. | Judgement: the run on the owner's machine and real corpora is reported in the pull request; CI has neither. |
| T7 | Each test catches a mistake that no other test catches. The size of the tests is a signal, not a target: never delete a good test to make it smaller. | Two tests of one thing cost twice to run and to change, and find nothing more. | Judgement: only a break of the code shows what a test alone catches. `.skills/azimuth/tools/check.py` warns when the tests are large beside the code |

Kinds of test file this repository accepts:

- **End-to-end macro tests**: a real path driven end to end, covering several functionalities in one run. The round trip is the model: raw source in, file out, compared against the source (`test_roundtrip.py`, `test_cases.py`, `test_quickstart.py`, `test_commands.py`, `test_config.py`, `test_gltf.py`, `test_verify.py`).
- **Repository-rule tests**: one function per rule, in `tests/test_rules.py`.

## Lint and architecture

| ID | Rule | Why | Enforced by |
|---|---|---|---|
| L1 | Lint is a short, chosen list of rules, each with its reason written beside it, at a pinned linter version. `uv run ruff check` stays green; the rules flag likely bugs, not style. | A rule nobody can explain gets disabled; an unpinned linter fails on a day nothing changed. | Hook / CI: `uv.lock` pins ruff and CI syncs with `--locked`; reasons sit beside `[tool.ruff.lint]` in `pyproject.toml` |
| L2 | The pre-push hook and CI run the same commands. The hook runs them through `.skills/azimuth/tools/check.py`; CI runs them as steps of `tests.yml` and `docs.yml`, which must list the commands of `[checks]` in `azimuth.toml`. | One definition of "the checks pass". | Hook / CI |
| L3 | An architecture rule (import layers, file layout, naming) is a test. | Prose about structure drifts; a test does not. | Test: `test_imports_stay_on_their_side`, `test_layers_know_nothing_of_what_they_ignore` |
| L4 | An API that was removed is banned by lint, with a message naming what replaced it. | It otherwise returns through old habits and old examples. | Judgement: no lint rule can tell which API a change removed; a `TID251` `banned-api` entry holds each one once added, and none exists today. |
| L5 | A `# noqa` comment names its rule code and, after ` - `, its reason. | A lint exception nobody can explain is never removed. | Test: `test_every_noqa_gives_its_reason` |
| L6 | Every row of this file names the test, lint rule or hook that holds it, or says `Judgement:` with the reason no check can; every test in `tests/test_rules.py` is cited by a row. | A rule without its check reads as a guarantee it is not, and a test without its rule cannot be judged. | Test: `test_every_rule_names_its_check` |

## Change flow

| ID | Rule | Why | Enforced by |
|---|---|---|---|
| C1 | Work happens on a branch and reaches `main` through a pull request. | The default branch always passed the checks. | Hook / CI: branch protection on `main` |
| C2 | A commit subject is `type(scope): <the behaviour that is now true>`. | The log reads as a list of what the system does. | Judgement: milestone 1 keeps it a review question; whether a subject states a behaviour is a reading. |
| C3 | A fix closes its issue with `Fixes #N: <what fixed it>`. | The issue records the cure, not only the symptom. | Judgement: milestone 1 keeps it a review question; which issue a change cures is a reading. |
| C4 | A pull request merges only with the full checks green. | A red merge becomes everyone's problem. | Hook / CI: branch protection requires `gate`, `build` and `pulsar/review` |
| C5 | The fast checks run before every push. | A push should not spend a CI run on what a second finds. | Hook / CI |
| C6 | Something noticed and left unfixed becomes a ticket (`.skills/azimuth/tickets/README.md`). | Otherwise it is found again from scratch. | Judgement: no check sees what a session noticed and did not write down. |

## Design

| ID | Rule | Why | Enforced by |
|---|---|---|---|
| D1 | Question whether new code is needed at all; prefer reuse or the smallest change that solves the actual problem. | Code that is not written has no bugs. | Judgement: whether new code was needed at all is a reading of the problem, not of the diff. |
| D2 | Before building anything bigger than a helper, look for an existing tool in the libraries already in use and in well-known open source. Report what was found and why it fits or does not. | The subsystem often exists. | Judgement: no check knows which existing tools could have served. |
| D3 | A comment states a non-obvious constraint in one to three lines. | A wall of text is skipped as fast as no comment. | Test: `test_comment_blocks_stay_short` |
| D4 | Ask the owner only for what only the owner can give: an account, a payment, a licence or licensed files, a new dependency, or a change to `GOALS.md`. An unattended session moves such an issue to `ready-for-human` with the question. Any other unclear requirement, scope or design choice is decided by the session: it takes the option easiest to undo (a switch whose default keeps today's behaviour when the change reaches every rig or every clip), and the pull request states the choice and the reason. What another issue can deliver (a missing tool, missing data, a failing check) is a blocker, not a question: the issue becomes `blocked` on that issue. | The owner's time is the scarcest resource; a stated choice that is easy to undo costs less than a question that waits a day. | Judgement: whether only the owner could answer a question is a reading of the question. |
| D5 | No comment follows code on the same line in `src/`, `tools/` or `scripts/`; `# noqa` and `# type:` stay, because tools read them. | A comment beside code stretches the line and is read last or not at all. | Test: `test_no_comment_follows_code` |

## Project rules

| ID | Rule | Why | Enforced by |
|---|---|---|---|
| P1 | The library (`src/poseydon/`, which owns every contract) and the tooling around it (`scripts/`, `tools/`, `configs/`, `tests/`, `data/`) stay apart, in code and in docs. The library never imports the tooling, and no library string names a tooling path, a `data/<dataset>` folder or a tracked rig. | The library is what users install; the tooling is this repository's own. | Test: `test_imports_stay_on_their_side` |
| P2 | Design specs and implementation plans are working notes: they stay under `tmp/` (gitignored), never in `docs/`, and nothing cites them. Reasoning that matters goes into docstrings, commit messages and the docs pages. | Nobody else can read a working note. | Test: `test_no_file_cites_a_working_note` |
| P3 | The docs site is public: nothing private goes in `docs/` (no host names, credentials, home paths, emails, private IPs, licensed vendor data). | Everything in `docs/` is published. | Test: `test_public_docs_hold_nothing_private` |
| P4 | Python runs only through `uv run`, never a bare host `python`. The docs tools and the ticket scripts are the exception: standard library, plain `python3`. | `uv run` syncs `.venv` from `uv.lock` first, so every run sees the locked environment. | Test: `test_python_runs_only_through_uv` |
| P5 | Before changing motion, meshes, rest poses, reference frames or the round trip, and before calling such work done, run the `verify-motion` skill. An unattended session that cannot run it (no FBX SDK, no fitting corpus) moves the issue to `blocked` on the open issue for what is missing (opening it if there is none); the issue is not the owner's. | The synthetic corpora cannot show every way a real rig goes wrong. | Judgement: no check tells which change touches motion, and the skill needs the FBX SDK and corpora CI lacks. |
| P6 | Don't bloat `scripts/`: extend the existing entry point rather than adding a script for a one-off check. Probes go in gitignored `tmp/`. | Every script is maintained forever. | Test: `test_map_names_every_package_script_and_test` (a new file in `scripts/` that the map does not name fails); whether the script was needed at all is Judgement: a reading of the problem. |
| P7 | What a character or dataset needs lives in data and configs, not code. Keep the design modular. | New rigs, datasets, representations, models and processes keep arriving. | Test: `test_imports_stay_on_their_side` for names in library strings; the rest is Judgement: whether a design is modular is not a pattern a scan can match. |
| P8 | Agents leave the owner's files alone: the steering files, the agent instructions, CI, the verifier's limits, the files that decide what the checks run, and `uv.lock`. A new dependency is the owner's decision. | The owner decides what the gates run and what the wheel depends on. | Hook: `[protect]` in `.skills/pulsar/config.toml`, held by `.skills/pulsar/hooks/guard.py` |
| P9 | Every third-party module the library imports is a declared dependency of the wheel; one from an opt-in group only behind a guard. | `pip install poseydon` must run with no checkout. | Test: `test_library_imports_only_what_the_wheel_declares` |
| P10 | A rig manifest names its joints, never indexes them. | An index breaks silently when a joint is added or removed. | Test: `test_tracked_manifests_name_their_joints` |
| P11 | Every numeric bound in `configs/verify/verify.yaml` names its unit. | A bound without a unit cannot be judged. | Test: `test_verifier_bounds_state_their_unit` |
| P12 | The docs map names every package, script and test file, and the docs check passes. | A file the map leaves out is invisible to the next reader. | Test: `test_map_names_every_package_script_and_test`, `test_docs_check_passes` |
| P13 | Git tracks no vendor or derived file: no motion, mesh, array or weights file, nothing under the scratch and output folders, and under `data/` only the Truebones manifests, clip labels and clip index. | Vendor files are licensed, and derived files are rebuilt from them. | Test: `test_no_vendor_or_derived_file_is_tracked` |
| P14 | `poseydon list` prints every registry the library defines, each with its names. | A component a user cannot list is one they cannot name in a config. | Test: `test_list_prints_every_registry` |
| P15 | Every package `__init__.py` declares `__all__`: a name is public when `scripts/`, `tools/`, `tests/` or the docs use it, internal otherwise. | No check can tell a public name from an internal one unless it is written down. | Test: `test_every_package_declares_its_public_names` (each package declares `__all__` and each listed name imports); that every name the tooling uses is listed is Judgement until #190. |
| P16 | The User Guide (`docs/parallax/pages/user-guide/`) follows "Writing the User Guide" in `docs/parallax/pages/agent-guide/index.md`: ASD-STE100 sentences, words explained in passing and no glossary, examples rather than dataset or code names, each page opening with what its subject is and why it exists. New and rewritten pages follow it; the others move to it page by page (#232). | The reader holds a picture of the system from short, exact sentences and checkable examples, and a reader whose first language is not English reads them as well. | Judgement: whether a sentence holds one fact and explains its words is a reading of the prose. |
