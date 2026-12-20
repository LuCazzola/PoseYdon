# Method: lion

One session does all the work: plan, code, review. It is the cheap method. Use it for a task that fits in your head.

1. **Plan.** Write the plan as a comment on the issue, before any code: the files you will change, the test that will prove each acceptance check, and what you will leave alone. Five lines are enough.
2. **Test first.** Write the test for each acceptance check and watch it fail.
3. **Code.** Change the code until the tests pass. Match the conventions of the code around your change.
4. **Review as a stranger.** Read `git diff` from the top as someone who did not write it. For each hunk ask: does the issue ask for this? Remove what it does not ask for.
5. **Check.** Run the checks. A red check is yours to fix.

You wrote the code, so your own review is weak. The reviewer agent is the real one: give it the plan, in the pull request description.
