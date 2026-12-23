# Method: lion

One session does all the work: plan, code, review. It is the cheap method, for a task that fits in your head.

1. **Plan.** Before any code, comment your plan on the issue, in five lines. Name the files you will change, the test that proves each acceptance check, and what you leave alone.
2. **Test first.** Write the test for each acceptance check and watch it fail.
3. **Code.** Change the code until the tests pass. Match the conventions of the code around your change.
4. **Review as a stranger.** Commit. Read the issue and your plan again, then `git diff origin/<target branch>...HEAD` as someone who did not write it. A plain `git diff` leaves out new files and earlier commits. Remove each hunk that the issue does not ask for.
5. **Check.** Run the checks. A red check is yours to fix.

Your own review is weak, because you wrote the code. Give the reviewer agent your plan, in the pull request.
