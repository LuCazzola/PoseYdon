## Your step: one issue, one pull request

Your issue number, your branch and your deadline are at the end of this prompt.
The checkout is already on that branch, from `main`, with its environment synced.

1. Read the issue and check it against the code as it is now. If it is already
   fixed or was never true, close it with
   `python3 docs/parallax/tools/close_ticket.py <N> --comment "<where it was fixed, or why it is wrong>"`
   (add `--reason "not planned"` when it was wrong), and stop.
2. Write the test first and watch it fail, then change the code until it passes.
3. Run `uv run ruff check`, `uv run pytest -q`,
   `uv run pytest -q tests/test_roundtrip.py tests/test_cases.py --dataset synthetic_glb`
   and `python3 docs/parallax/tools/check_docs.py`, and update the docs in the same change.
4. Commit, naming each file you add (`git add <path>`, never `git add -A` or
   `git add .`: the sandbox leaves placeholder files in the checkout that are not yours).
5. Push with `git push origin HEAD`, open a pull request whose body has the line
   `Fixes #<N>: <what fixed it>`, and turn on auto-merge (`gh pr merge --auto --merge`).
6. Watch the checks (`gh pr checks`). A red check is yours to fix on the same
   branch. When the pull request conflicts with `main`: `git fetch origin main`,
   `git merge origin/main`, resolve, run step 3 again, commit and push.

After three failed attempts, or when the deadline is near and the work is not
done: comment on the issue what was tried and what was seen, label it `stuck`,
close the pull request if one is open, and stop.

End with five lines: what changed, the pull request, what you ran and saw, what
is left, and whether the guard holds the pull request for the owner.
