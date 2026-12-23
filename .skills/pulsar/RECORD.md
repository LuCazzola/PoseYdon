**<agent>** · <session> · <date> <time>

- **Done:** <what changed, one or two lines>
- **Left:** <what the next session should pick up, or "nothing">
- **Blocked by:** <`#<n>` of the issue that blocks it, what only the human can give, or "nothing">

`pulsar record <n> --done "..." --left "..." --blocked-by "..."` writes it, with the header line. A longer text, such as findings, goes first with `--text <file>`. A question to the human is `pulsar ask <n>`, never a record.
