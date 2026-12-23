# PoseYdon

Research infrastructure for neural motion (`poseydon` package): generation,
in-betweening, blending and cross-topology retargeting on characters of any
shape, from the vendor's rig back onto that same rig.

## Goals

Read `GOALS.md` before choosing work: it is the owner's steering file, the goals in order. Each
goal's "done when" is in the GitHub milestone of the same number. Only the owner edits it.

## Talking to the owner

Write to the owner in ASD-STE100 (Simplified Technical English), as `.skills/pulsar/WRITING.md`
describes: the conclusion first, one fact per sentence, 20 words at most, lists for three or more
items. Say what the owner must know or decide; leave out the steps you took. Never drop a fact.

<!-- parallax:start -->
## Docs

Docs live in `docs/parallax/`; start every task at `docs/parallax/pages/index.md`. The code is the oracle, docs
follow, and neither implies correctness: treat a doc claim as a lead and check it in the
code. Update the docs in the same change as the code, and never change code to match a doc.
<!-- parallax:end -->

<!-- azimuth:start -->
## Development

`.skills/azimuth/RULES.md` is how this repository is developed; read it before changing code, and say which rule you bend and why when you bend one. Run `python3 .skills/azimuth/tools/check.py` before a push and add `--full` before a pull request. Park what you notice and do not fix as a ticket: `.skills/azimuth/tickets/README.md`.
<!-- azimuth:end -->

## Running things

Everything Python runs through `uv run` (Linux x86-64, Python 3.11, never a
bare host `python`); `uv run` syncs `.venv` from `uv.lock` first. Two things
need nothing from `poseydon` and run with plain `python3`: the docs tools and
the ticket scripts (standard library and the host's `gh` login).

- Dependencies live in `pyproject.toml` + `uv.lock`: `uv add <pkg> [--group <g>]`.
  Opt-in groups: `fbx` (the Autodesk SDK), `text` (`transformers`, for
  `tools/build_joint_name_cache.py`). A plain `uv sync` drops them; `uv sync --group fbx`.
- Third-party binaries go in `third_party/` (ignored), fetched by
  `scripts/fetch_third_party.sh`: Blender 4.1 always, the FBX SDK wheel only
  with `--accept-fbx-license`.
- Configs are draccus dataclasses (`src/poseydon/config.py`) over `configs/`;
  overrides are `--key value`: `--data unimate`, `--model.type anytop`.
- Lint: `uv run ruff check` must stay green; the rules flag likely bugs, not style.
- Tests: `uv run pytest -q` (the synthetic corpus, built by the run; `--dataset synthetic_glb` for the skinned one, `--dataset objaverse|truebones|unimate` for a real one)
- Docs site: `python3 docs/parallax/tools/serve.py` (http://127.0.0.1:8000)
- Docs check: `python3 docs/parallax/tools/check_docs.py` and `python3 docs/parallax/tools/serve.py --build` (strict)
- The site: `.github/workflows/docs-publish.yml` builds it from `main`, checks it for leaks and puts it in the public repository `LuCazzola-Docs/PoseYdon`. `python3 docs/parallax/tools/publish.py --check` runs the check here.

## pulsar

This repository is advanced by scheduled agents. `@.skills/pulsar/RULES.md` is binding in every session. A session started as a pulsar agent follows `.skills/pulsar/PROTOCOL.md`.

<!-- parallax-explorer:start -->
## Finding code

To find code, or what calls it, ask the code graph: `python3 docs/parallax/tools/explorer.py "<question or names>"`.
For what code does not say (decisions, measured facts, recipes, how to test), read `docs/parallax/pages/agent-guide/`.
<!-- parallax-explorer:end -->
