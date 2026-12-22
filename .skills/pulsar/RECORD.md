**<agent>** · <session> · <date> <time>

- **Done:** <what changed, one or two lines>
- **Left:** <what the next session should pick up, or "nothing">
- **Blocked by:** <`#<n>` of the issue that blocks it, what only the human can give, or "nothing">

Post it with `pulsar record <n> --done "..." --left "..." --blocked-by "..."`, which writes the header line. A longer text goes in a file and stands first: `--ask <file>` for a question to the human, `--text <file>` for anything else, such as a review's findings.
