## Your step: `main` is red, make it green

The last run of the tests or of the docs check on `main` failed, so no other work
runs tonight. Your branch and your deadline are at the end of this prompt; the
checkout is already on that branch, from `main`, with its environment synced.

1. Find what failed and why: `gh run list --branch main --event push --limit 6`,
   then `gh run view <id> --log-failed`. Reproduce it here.
2. Fix the cause in the code, the test or the docs, whichever is wrong, under the
   rules above: a failing check is never fixed by weakening it.
3. Run `uv run ruff check`, `uv run pytest -q`,
   `uv run pytest -q tests/test_roundtrip.py tests/test_cases.py --dataset synthetic_glb`
   and `python3 docs/parallax/tools/check_docs.py`.
4. Commit, naming each file you add (never `git add -A` or `git add .`), push with
   `git push origin HEAD`, open a pull request that says what broke `main` and what
   fixes it, and turn on auto-merge (`gh pr merge --auto --merge`). Watch the checks.

If the fix needs an owner-only path or you cannot find it by the deadline, open a
`needs-owner` issue with what failed, what you tried and what you saw.

End with five lines: what broke, the pull request, what you ran and saw, what is
left, and whether the guard holds the pull request for the owner.
