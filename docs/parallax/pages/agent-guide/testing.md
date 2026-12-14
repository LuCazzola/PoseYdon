# Testing

The library, tests and scripts run through `uv run`, which syncs `.venv` from `uv.lock`
first (Linux x86-64, Python 3.11). The docs site and the ticket scripts are the two
exceptions: they need nothing from `poseydon` and run with plain `python3`.

## Lint

```bash
uv run ruff check
```

The rules (`[tool.ruff.lint]` in `pyproject.toml`) flag likely bugs, not style: unused
or undefined names, closures over a loop variable, blind `except`. The code's dense
one-liners are house style and stay allowed. Keep it green; a deliberate exception takes
a `# noqa: <code> - <reason>`.

## Test suite

```bash
uv run pytest -q
```

Without the FBX SDK, the FBX rigs of `test_round_trip_mesh` (`tests/test_roundtrip.py`) and all of
`tests/test_verify.py` skip (GLB rigs need no SDK), and a note at the end of the run says so. To check both
formats, install it once (`scripts/fetch_third_party.sh --accept-fbx-license`, then
`uv sync --group fbx`); a plain `uv sync` removes it again.

- `--dataset <name>` (default `truebones`, `tests/conftest.py`) picks the corpus
  `data/<name>/` and the config `configs/data/<name>.yaml`; raw files come from that
  config's `paths.raw`.
- There is one round-trip test per clip, so `-k Rig` or `-k Rig/action` narrows a run.
- The round-trip tests need a prepared corpus and the raw vendor files, which are
  licensed and not in git.

## Motion verifier

```bash
scripts/verify_motion.sh --data truebones --rig Camel   # or --smoke
```

One FBX or BVH, with no source clip (a BVH has no mesh, so only its joints are judged):

```bash
scripts/verify_motion.sh file FILE.bvh --reference SOURCE.bvh        # or --rig Camel --data truebones
```

It builds and judges with `uv run` and reads each file a second time in Blender
(`third_party/blender/blender`, or `$BLENDER`). The run directory goes to
`tmp/verify` by default (`--out DIR` moves it). Its knobs and smoke set are in `configs/verify/verify.yaml`.
A rig takes about 4 minutes; the first run on a rig also measures its vendor clips for C5's limits
(about 20 s a clip), cached under `tmp/verify/limits/`. A run reads the prepared corpus from disk: it does
not re-run stage 1 or 2, so rebuild the rig first when the change is there.
See [Verification](../user-guide/verification.md). Agents follow the `verify-motion` skill
(`.claude/skills/verify-motion/SKILL.md`): baseline first, read the sheets, quote the report.

## Docs checks

```bash
python3 docs/parallax/tools/check_docs.py
```

This checks that the paths docs name exist, that each User Guide page has a `Code:` line,
and that API stubs match the packages. A pass means they match, not that what they say
is right.

The site must also build with `--strict`:

```bash
python3 docs/parallax/tools/serve.py --build
```

## Preview the site

```bash
python3 docs/parallax/tools/serve.py
```

Then open <http://127.0.0.1:8000>. It reloads as pages change. It needs only Python: the first run
without `uv` sets up the tools in a private folder, ignored by git. Versions are pinned in
`docs/parallax/requirements.txt`, the one place to change them.
