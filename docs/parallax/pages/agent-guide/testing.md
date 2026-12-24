# Testing

The library, tests and scripts run through `uv run`, which syncs `.venv` from `uv.lock`
first (Linux x86-64, Python 3.11). The docs site and the ticket scripts are the two
exceptions: they need nothing from `poseydon` and run with plain `python3`.
`tests/test_commands.py` keeps it so: it fails on a line of a tracked Markdown page or shell
script that starts a bare `python` or `python3` on anything but a file under `docs/parallax/tools/`
or `.skills/<plugin>/tools/` (where the ticket scripts live, `.skills/azimuth/tools/`).

## Lint

```bash
uv run ruff check
```

The rules (`[tool.ruff.lint]` in `pyproject.toml`) flag likely bugs: unused
or undefined names, closures over a loop variable, blind `except`. The selection also takes
modernisation and simplification rules (`UP`, `SIM`, `C4`, `PIE`, `PERF`). The code's dense
one-liners are house style and stay allowed. Keep it green; a deliberate exception takes
a `# noqa: <code> - <reason>`, and `tests/test_rules.py` fails on one in a tracked Python file that lacks
the code or the reason.

## Test suite

```bash
uv run pytest -q
```

Two corpora are made in code, so the suite needs no licensed file (with the FBX SDK,
`tests/test_verify.py` also reads the real corpora that are present, below). Both are what CI runs
(`.github/workflows/tests.yml`, with ruff, one `pytest` call per corpus) and what an agent runs anywhere:

| `--dataset` | Made by | Raw source | Recipe |
|---|---|---|---|
| `synthetic` (the default) | `tests/synthetic.py` | BVH text, two rigs with no mesh | Truebones' (`configs/data/synthetic.yaml`) |
| `synthetic_glb` | `tests/synthetic_glb.py` | skinned GLB files, written byte by byte | Objaverse's `prepare` and `clips`, inherited; Truebones' `reduce`; its own paths, `source:` block, blacklist and loader (`configs/data/synthetic_glb.yaml`) |

Each is written and taken through every stage afresh at the start of a run that names it
(`tests/conftest.py`, into `data/<name>/` and `data/_raw/<name>/`, ignored by git), a single test file
or `--collect-only` included, so two runs at once in one checkout disturb each other.

`synthetic_glb` is one rig and one walk plus variations. Each variation gives the rig (`RIGS`) or the
clip (`TAKES`) one property real assets have, and declares what the pipeline must make of it: kept,
cut, dropped by a named filter, or the rig skipped. A rig whose property changes a take's outcome
declares that take's outcome for itself (`Rig.takes`). `tests/test_cases.py` checks every declaration,
and that the index holds no other clip of those rigs.
A property seen on real data that the pipeline must survive, filter or catch is added there as one
more variation, with its expected outcome.

A synthetic corpus is trusted only for what it has been shown to catch. Before relying on it for a
part of the library, break that part and watch a synthetic run go red; where real data is on the
machine, the same break must go red there too. Neither corpus reads an FBX file, grounds on a mesh
(`ground: mesh`) or builds a Truebones rest asset: those run only on the real corpora.

`tests/test_quickstart.py` holds these tests ([what they assert](../user-guide/verification.md)):

- `test_quickstart`, once per registered model, on `synthetic` only. The corpus has no joint-name cache,
  so `joint_names` must fail on the first clip and name the cache path in the corpus's own `cache_dir`.
  Then real clips are normalized, denormalized, rebuilt and
  exported with `poseydon export` as a generated clip would be, and must match the raw source, its stretched
  joints held at their offset (a generated clip has no record of a clip's own joint translation), after one
  rigid fit about the up axis. Without the FBX SDK, an FBX export must exit 2 with one line naming both install routes. Then the model trains a few steps. A model with an `encode` blends
  two clips of each rig with `Blend`, and the output must have the clip's shape and be finite; on a
  model with none, `Blend` must raise. A model with an `encode` also retargets with `poseydon retarget`, and the
  default run's clip is exported and checked. The same model then blends through `poseydon sample`, with
  `operation: {type: blend, ...}` naming a clip of each rig and sampling on the second, and both samples
  must be finite and as long as asked, and the first is exported and checked. Then `poseydon sample` in-betweens a clip named in
  `operation: {type: inbetween, ...}` in 4 strided steps, whose last is not step 0, and the held frames must be within
  `HELD` of the clip's frames, root-relative, as a fraction of its extent. Every model in-betweens. Last the model
  generates on each rig. Every
  exported file must have the source rig's structure and the frame count asked.
- `test_pipeline_matches_sample`, on `synthetic` only: `MotionPipeline.generate` gives the clip `poseydon sample`
  writes, on both rigs, and another seed gives another clip. In `test_guide_snippets`, the first block that calls
  `pipe.generate` must give an `Animation` on the rig and one on the source rig, with the asked frames. The block that
  calls `pipe.inbetween`, `pipe.blend` and `pipe.retarget` gives each result on its rig, with the frames of its input
  clip. Neither block may leave a new file in the folder.
- `test_pipeline_operations_match_commands`, on `synthetic` only: with `keep_last=False`, `inbetween` and `blend` give
  the clips of `poseydon sample`, and `retarget` that of `poseydon retarget`, within `SAME` of the clip's extent;
  another seed gives another clip. `inbetween` runs with `anytop` and with `modiffae`. With the default, each result
  has its input's frames. The frames `inbetween` of `anytop` holds
  are within `HELD_FK` of the clip's under `fk` and within `HELD` under the recorded reconstruction; the tail is
  compared with each side's root XZ taken off. The middle is new. With `modiffae`, a clip that differs only in the
  middle gives the same in-between, so its encoder does not read the frames to generate.
  `decode_positions` refuses a reconstruction without rotations, with the reason.
- `test_pipeline_operations_refuse`, on `synthetic` only: a model without an encoder (in-betweening too, when it has
  `clean_motion` in `requires`), a rig or
  a clip prepared by another chain, impossible `head` and `tail` counts, and a one-frame clip with `keep_last=False`.
  A model of the user's own whose `encode` returns one tensor blends and retargets, and one whose `encode` returns a
  dict is refused. A model of the user's own shows what the encoder of an in-between gets: the held frames, zeros
  elsewhere, the sample's masks and `temporal_valid`. Its latent changes the result.
- `test_pipeline_refusals`, on `synthetic` only: what a `MotionPipeline` refuses, a checkpoint with no recorded chain,
  and one trained with joint names.
- `test_commands_run_through_the_pipeline`, on `synthetic` only: with no checkpoint, `poseydon sample` writes three
  finite and different samples, and `MotionPipeline.from_config` with `generate` gives the clip it writes for one,
  within `SAME`, and the untrained weights are those the config's seed gives. `--reconstruct.type positions` writes
  positions only. The command and `from_config` refuse a checkpoint of another recipe, and no file is written.
  `from_config` keeps the `prepare` chain the checkpoint records.
- `test_pipeline_takes_own_parts`, on `synthetic` only: a control given to `generate`, `inbetween`, `blend` or
  `retarget` runs at every step, after the operation's own. It sees a pinned latent with `modiffae`. A model put into the pipeline is refused by a method that
  cannot use it, with the reason.
- `test_rig_matches_the_dataset`: a `Rig` made from the raw files and one loaded from the prepared corpus give the
  features `MotionDataset` gives, on every moving clip of `synthetic`. A loaded one gives them on `synthetic_glb` too,
  whose chain reorders the joints (`bfs_order`), on the clips no `clips:` op cut. There `Rig.restore` must also bring
  each prepared clip back onto the source rig, and each joint that `prune_unskinned` keeps must be where the source has
  it. A `Rig` with no clip is refused.
- `test_a_manifest_from_python`, on `synthetic` only: a mapping and a `SkeletonManifest` give the prepared clips,
  features and statistics of the manifest file, and the clip of `MotionPipeline.rig`, bit for bit. A wrong value is
  refused with the character and the key. `to_mapping` of each tracked manifest and of manifests made by hand is read
  back as the same manifest. A rig made in Python has no corpus, so a mesh ground, its rest asset and
  joint names with no file say why.
- `test_corpus_dataset_matches_build_dataset`: `MotionDataset.from_corpus` and `build_dataset` give equal items on
  `synthetic`, and `index=` limits the items to the clips it holds.
- `test_a_rig_without_a_training_clip_is_refused`: on `synthetic`, a rig whose only clip has one frame gets no
  statistics. Stage 2 fails it and removes the file an earlier build left. `Rig.load` names the missing file, and
  refuses a `stats.npz` with NaN in it, as a corpus built before that check holds.
- `test_guide_snippets`: every Python block of [PoseYdon in Python](../user-guide/python.md), at most 15 lines each,
  runs from the built wheel in an empty folder, and the clip the first one restores is compared with its source.
  The training block runs once, on a copy of the corpus. Each loss of its loop must be finite, the weights must change,
  and it must import neither `lightning` nor `poseydon.config`.
  The block that imports `mine` runs once, beside the block that defines those parts, saved as the module `mine`; the
  user's model, sampler, control and loss must each record a call. The block that defines a character runs only on the
  rig it names, and must give the statistics and the features that the manifest file gives.
  The dataset prepared from Python runs once, in a folder that holds only the raw files of its character. Its clips,
  arrays and manifest must be those of the synthetic corpus.
  The training from Python runs once, beside a copy of the corpus. Its checkpoint must generate on that corpus, and a
  rig that the pipeline makes from raw files must have the statistics and the features of the corpus.
- `test_training_from_python`, on `synthetic` only: one short training from YAML and from Python objects gives the same
  recipe and bit-equal weights. A model, a loss and a clip op that are not registered train, prepare and load again.
  A process that did not import their module gets an error that names it, and the library does not import it.
  Each wrong thing in a slot is a `TypeError` that names the slot. `api.prepare` and `api.train` then write no file.
  A dataset prepared from Python objects, with no manifest file, holds the files of one prepared from YAML, and two
  training steps on each record the same recipe but for the corpus path. A manifest file that says something else
  stays, a refused call writes nothing (an unknown action is refused after stage 1), no character is an error that names
  the folder, and training without a `loader` is refused. A corpus with clips held out by `splits=` equals one whose
  label files were edited by hand. Its training dataset leaves those clips out, and a refused `splits=` changes no file.
- `test_getting_started`: every command and Python block of [Getting started](../user-guide/getting-started.md), in
  the page's order, from the built wheel in an empty folder. Only the `pip install` line is left out. The Python
  block has at most 25 lines. The exported BVH must have the joint names and the frame count that the page gives.
- `test_wheel_outside_the_checkout`: the built wheel, installed alone and run from an empty folder,
  once per command and through the whole quickstart (prepare, train, sample, export), once as
  commands, once as Python through `poseydon.api`, and once as commands on a model, a prepare stage and a clip op the user
  registers from a module in that folder (`--custom_imports`), with `poseydon list` printing them beside the library's names.
  With `POSEYDON_WHEEL_DECLARED_DEPS=1` it also runs the quickstart with the wheel's declared
  dependencies installed alone (off in `gate`; meant for the nightly run). A subprocess that a signal
  kills fails the test with its return code and, when Python could write it, its Python stack.
- `test_generated_glb`, once per registered model, in the default `synthetic` run. It builds `synthetic_glb` itself
  and trains a few steps. It runs generate and in-between, and, for a model with `encode`, retarget and blend.
  A model that `CANNOT_GENERATE` names does not generate, but it retargets and blends. It may refuse to in-between.
  Each clip is exported with `--format glb`. The test checks the node names, parents and frame count read back.
  `gate` judges each generated GLB with the motion verifier. The verdict must be PASS.
  C1, C2a and C5-stability are among the lines that pass.
  C5-stability compares joint positions after one fitted similarity. So a clip turned or lifted as a whole passes.
  A turned joint that moves no other joint passes also.
- `test_judges`, once per judge, on `synthetic` only. `poseydon judge` must pass a clean clip on every judge and exit 0.
  The same clip with the break that `BREAKS` names must fail that judge and exit 1. `BREAKS` also names the other judges
  that may fail on that break. `poseydon.api.judge` must give what the command prints.
  On a rig that names no feet, `foot_skate` must give no verdict, and its count line must give the clips as not judged.
- `test_judge_takes_a_checkpoint`, on `synthetic` only. `poseydon judge --checkpoint` must judge the clips it generates
  from the newest checkpoint of a folder, and count them per judge. A model with NaN weights must fail every judge, and
  a `modiffae` checkpoint or a file that is no checkpoint must exit 2.
  A rig that names no feet must get no `foot_skate` verdict on its generated clips, from a sound or a diverged model.
- `test_thresholds_come_from_the_corpus`, on `synthetic` only. `poseydon judge --calibrate` writes one entry per judge,
  and the corpus's clips must pass each written threshold at its percentile. `--thresholds` must change a verdict.
  When no rig names feet, the file must have no `foot_skate` entry and must name it under `not_calibrated`.
- `test_judge_reads_what_sample_and_export_write`: on each rig, a clip of `poseydon sample` and its two BVH exports
  (`source` and `prepared`) must get the same verdicts, with values within 1e-6. A clip that is not finite fails every
  judge. A file that names no rig, holds no motion or has another suffix exits 2, with a line that says why.
- `test_wheel_outside_the_checkout[quickstart-link-declared-deps]`, only with `POSEYDON_WHEEL_DECLARED_DEPS=1`: the
  same quickstart, with poseydon installed from the repository link that `README.md` shows, at the commit of `HEAD`
  and with the dependency versions of `uv.lock`. It tests the commit, not the working copy. A commit that is not on
  GitHub fails the case, with a message that says to push it.

`tests/test_gltf.py` holds three tests, and none needs the FBX SDK:

- `test_reader_gives_world_bind_takes_and_skin`: the GLB reader and writer on one file built in the test from known numbers.
- `test_verifier_judges_a_glb_rig`: the motion verifier on `synthetic_glb`, which the test builds itself in a run on
  another dataset. A built round trip of Critter and of Mirror must be PASS. Then each fault put in Critter's files must
  turn the check that owns it red: a turned joint, a moved bind, a lost skin, slower keys, a file cut in half and a misplaced model view.
  The test also restores two clips of Puppet in memory with no clip record.
  Its two removed roots and the leaf under them must be at their bind offsets from the pelvis, in every frame.
- `test_smoke_runs_what_the_config_names`: `--smoke` builds the datasets that the config names, and skips one that is not
  on this machine.

`tests/test_sampling.py` needs no corpus: every registered process and sampler runs against the exact
denoiser of Gaussian data ([Operations](../user-guide/operations.md)), so a broken schedule, `to_z0` or
sampler step shows up without training a model.

A known gap is reported as an expected failure, and the test requires the gap's own error first, so
it fails once the gap is fixed and its entry has to be removed with the fix: `modiffae` cannot run
`generate` (`CANNOT_GENERATE`).

`tests/test_rules.py` holds the written repo rules a scan can check (`.skills/azimuth/RULES.md` names each one's test). Today it holds sixteen:
no tracked file under `src`, `configs`, `scripts`, `tools`, the docs pages or `README.md` sends the reader to a
specification or an implementation plan. Those are gitignored notes, so put the reasoning in the comment itself.
The site is public, so no tracked file under the docs pages or `README.md` holds a home path
(`/home/<name>`, `/Users/<name>`), an email address, a private IPv4 address (`10/8`, `172.16/12`,
`192.168/16`), an ssh `<user>@<host>:` target, a `.local`, `.lan` or `.internal` host name, or a
credential-shaped token (a GitHub token prefix, an AWS access key id, a PEM private-key header).
The loopback address of the local docs server is fine, and so is a file name with `.local.` inside it.
The library stays apart from the tooling: no Python file under `src/poseydon/` imports `scripts`, `tools`
or `tests`. In a checkout the editable install puts the repo root on `sys.path`, so such an import
would otherwise pass. A file under `docs/parallax/tools/` imports only the standard library and its
sibling modules, because those tools run with a bare `python3`. The scan reads every `import`
statement with `ast`, including ones inside a function.
`pip install poseydon` brings only `[project] dependencies` (`pyproject.toml`), while `uv sync` adds the
`dev` and `train` groups and `test_wheel_outside_the_checkout` borrows that environment outside its
two `declared-deps` cases, so a second scan checks the library's third-party imports: each module's
distribution (found through `importlib.metadata`, or the module's own name when nothing installed
provides it) is a `[project]` dependency. A package only a dependency group provides (`wandb`,
`transformers`, `fbx`) is imported inside a function, or inside a `try` whose handler catches
`ImportError`, never bare at module level; any other package fails.
No string in the library names a path under `scripts/`, `tools/` or `tests/`, or a `data/<dataset>` folder,
because a pip install has none of them and a dataset's paths belong in its config. The same test reads every
string constant with `ast`, including the pieces of an f-string or of implicitly joined literals. It skips
docstrings, and comments are not constants. An error message says what is missing, not which repo script
builds it.
Nor does a library string start with a tracked rig's name, because what one character needs lives in data
and configs. A rig's names are its folder under `data/<dataset>/rigs/` and the word that heads most of the
joints its manifest names and no other rig's joints (`Sabrecat`, `Elk`, `NPC`). A word that many rigs share,
such as `Bip01`, is a naming convention and names no rig. The name has to end the string or be followed by
something other than a lowercase letter, so `Catalog` does not match the `Cat` rig.
Nor does a library string start with a dataset's name, the stem of a `configs/data/*.yaml` file such as `truebones`:
a corpus's name is the folder of its `paths.root`, so overriding `paths.root` renames it.

Inside the library, the generation layers keep to what each part must know nothing about, as the
[Generation contracts](generation.md) page says. `LAYERS` in the test maps that column to modules a
layer may not import, and every `import` in the layer's files is read with `ast`, relative ones and
ones inside a function included:

| Layer | May not import |
|---|---|
| `poseydon.process` | the motion side: `features`, `io`, `ingest`, `build`, `data`, `augment`, `export`, `conditioners`, `solvers`, and `core`'s `skeleton`, `topology`, `kinematics`, `torch_kinematics`, `animation`, `rotations`, `spec`, `authority` |
| `poseydon.models` | `poseydon.sampling` |
| `poseydon.sampling`, its controls included | `poseydon.ops` |
| `poseydon.ops` | `poseydon.models`, except `poseydon.models.base`, the denoiser contract that every sampler and operation calls |

A new motion-side package goes into `MOTION_SIDE`.

A rig manifest names its joints and never indexes them: every tracked `data/*/rigs/<Rig>/manifest.yaml`
loads with `SkeletonManifest.load`, which refuses a joint that YAML reads as anything but a string (an
unquoted `3`, `yes`) in `facing`, `foot_joints` or `promote_root`. A joint whose name looks like a number is quoted.
Vendor files are licensed and prepared data is derived, so neither is committed: git tracks no motion,
mesh, array or weights file (`.fbx`, `.bvh`, `.glb`, `.gltf`, `.obj`, `.usd`, `.blend`, `.npz`, `.npy`,
`.pkl`, `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.h5`) anywhere, nothing under `tmp/`,
`third_party/`, `runs/`, `out/` or `artifacts/` (a `git add -f` gets past `.gitignore`, not this), and
under `data/` only what the [map](map.md) lists as tracked. The scan reads `git ls-files`, so a staged
file counts.
Every `noqa` comment in a tracked Python file names its rule code and, after ` - `, its reason.
A comment is at most three lines: no tracked Python file outside `third_party`, `data` and `.skills/pulsar` (the pulsar plugin's own files) holds a run of
more than three consecutive comment-only lines (read with `tokenize`, so a `#` inside a string or after
code does not count). A longer explanation is cut to the constraint itself or moved into the docstring it explains.
No comment follows code on the same line in a tracked Python file under `src/`, `tools/` or `scripts/`; only `# noqa` and `# type:` do.
Every numeric key in `configs/verify/verify.yaml` names its unit (fraction of rig extent, degrees, ratio,
matrix-element difference, or frames for `n_frames`) in its own comment or the comment block right above it.
Every module-level `Registry(...)` under `src/poseydon/` is in `registries()` (`src/poseydon/cli.py`),
so `poseydon list` prints it with its names; `poseydon list` with a kind it does not have exits 2.
Every package `__init__.py` under `src/poseydon/` declares `__all__`, its public names, and each name it lists is an attribute of the package or a submodule found by `importlib.util.find_spec` (`poseydon.io` lists `fbx` only when the FBX SDK is installed, so the star import holds without it); a star import of each package succeeds.
The rule table and the rule tests agree: every row of `.skills/azimuth/RULES.md` begins its
"Enforced by" column with `Lint`, `Test`, `Hook`, `Review question` or `Judgement:` and a reason, a
`Test` row cites a test, every backticked `test_*` name the "Enforced by" column cites is defined in some
`tests/test_*.py`, and every test in `tests/test_rules.py` is cited by a row. A new rule test
therefore lands with the row that cites it.
The [map](map.md) names every package under `src/poseydon/`, every tracked file under `scripts/`
(`__init__.py` aside) and every tracked `tests/test_*.py`, by its path in backticks (a test file
may go by its bare name); `tools/probe_*.py` is covered by the glob the map already writes.
And the [docs check](#docs-checks) exits 0 from the repo root; the strict site build needs its own tool
folder and stays in `.github/workflows/docs.yml`.

Without the FBX SDK, the FBX rigs of `test_round_trip_mesh` (`tests/test_roundtrip.py`) and all of
`tests/test_verify.py` skip (GLB rigs need no SDK), and a note at the end of the run says so. To check both
formats, install it once (`scripts/fetch_third_party.sh --accept-fbx-license`, then
`uv sync --group fbx`); a plain `uv sync` removes it again.

- `--dataset <name>` (default `synthetic`, `tests/conftest.py`) picks the corpus
  `data/<name>/` and the config `configs/data/<name>.yaml`; raw files come from that
  config's `paths.raw`.
- There is one round-trip test per clip, so `-k Rig` or `-k Rig/action` narrows a run.
- `test_prepared_clip_restores` asserts that what `RigRecord.prepare` returns, its joints in any order, goes back
  through `RigRecord.restore` onto the source rig's names and hierarchy, with the joints where the raw clip has them.
- `test_offsets_fitted_on_the_clips` holds one joint at a constant distance from its rest offset in the clips of one rig.
  It asserts that `enforce_rigid` with `joint_translation: fit` (off in every config) finds that offset, and that a clip
  restores exactly with its record and at the fitted offset without one.
- On any other dataset the round-trip tests need its prepared corpus and its raw vendor files,
  which are licensed and not in git.
- `tests/test_verify.py` reads the prepared `truebones` and `unimate` corpora in `data/` and their raw
  files, whatever `--dataset` says. With the SDK installed, a test there skips when one of its corpus's
  folders in `CORPUS_FOLDERS` (in that file) is absent, and the reason names that folder. A corpus that is
  present but half-built or broken fails. The tests that read no corpus still run.
  Four such tests hold what the FBX reader does with a mistyped or foreign object and what `close()` frees
  (`test_the_reader_keeps_a_mistyped_object` and the three after it): they need the FBX SDK and make their own small scene in code.
  `test_a_generated_fbx_stands_on_its_rig` trains a small model for five steps on Goat, samples one clip,
  exports it as FBX and judges the file. C1, C2a and C5-stability must pass. The other C5 lines judge the pose,
  so the test does not assert them. A clip turned or lifted as a whole passes, and so do a wrong bone length
  and a turned joint that moves no other joint. `gate` has no FBX SDK, so it runs only on a machine that has
  the SDK and the corpus: `uv run pytest -q tests/test_verify.py -k generated_fbx -rs`. `-rs` prints why it
  skips.

## What an agent may not change

No CI job holds a pull request for the owner. The scheduled agents (`.skills/pulsar/`) cannot
change the files listed under `[protect]` in `.skills/pulsar/config.toml`: the hook
`.skills/pulsar/hooks/guard.py` refuses the edit, and the runner pushes no branch that changes them.
A session the owner starts is free of this. The list holds the steering files,
the agent instructions, `.github`, the verifier's limits, the files that decide what the checks
run, and `uv.lock`, so a new dependency is the owner's change. The guard also keeps agents off
azimuth's rules, settings, tools and git hook, and off parallax's settings, tools and
dependencies, whatever the list says. The pulsar reviewer sends back a
pull request that weakens a check (`.skills/pulsar/RULES.md`, rule 7).

## Motion verifier

```bash
scripts/verify_motion.sh --data truebones --rig Camel   # or --smoke
```

A GLB rig is judged the same way, without the FBX SDK:

```bash
scripts/verify_motion.sh --data objaverse --rig RIG
scripts/verify_motion.sh file FILE.glb --rig RIG --data objaverse
```

`--reference SOURCE.glb` also works. Of a GLB with several clips, the clip index says which one each run reads.
The run holds the vendor GLB whole, so Blender does not read `1_source.glb`.
A Draco or meshopt compressed mesh, or one with blend shapes, is NOT RUN with its reason.

One FBX, GLB or BVH, with no source clip (a BVH has no mesh, so only its joints are judged):

```bash
scripts/verify_motion.sh file FILE.bvh --reference SOURCE.bvh        # or --rig Camel --data truebones
```

It builds and judges with `uv run` and reads each file a second time in Blender (`third_party/blender/blender`, or
`$BLENDER`). The run directory goes to `tmp/verify` by default (`--out DIR` moves it). Its knobs are in
`configs/verify/verify.yaml`, and so is the smoke set: `--smoke` judges every dataset under `smoke:` there, and the
script names none. To add a rig or a dataset, add it there. A dataset whose vendor files or `cache/` folder are not on
this machine is skipped with a line that names the missing folder. The last lines name each dataset, built or skipped,
and count the runs that got a verdict. A smoke run that judges nothing exits with an error. A rig takes about 4 minutes;
the first run on a rig also measures its vendor clips for C5's limits (about 20 s a clip), cached under
`tmp/verify/limits/`. The Objaverse rigs of the smoke set take about 10 seconds each. A run reads the prepared corpus
from disk: it does not re-run stage 1 or 2, so rebuild the rig first when the change is there. See
[Verification](../user-guide/verification.md). Agents follow the `verify-motion` skill
(`.claude/skills/verify-motion/SKILL.md`): baseline first, read the sheets, quote the report.

## All checks at once

```bash
python3 .skills/azimuth/tools/check.py          # fast: ruff and the docs check
python3 .skills/azimuth/tools/check.py --full   # then the suite on both corpora and the strict build
```

The commands are `[checks]` in `.skills/azimuth/azimuth.toml`, the same ones CI runs as steps of
`.github/workflows/tests.yml` and `.github/workflows/docs.yml`. `.githooks/pre-push` runs the fast ones before a push, once
`git config core.hooksPath .githooks` is set in the clone.

## Docs checks

```bash
python3 docs/parallax/tools/check_docs.py
```

This checks that the paths docs name exist, that each User Guide page has a `Code:` line,
and that API stubs match the packages. A path that git ignores is not checked: a clone may not
hold it. A pass means they match, not that what they say
is right. `test_docs_check_passes` (`tests/test_rules.py`) runs it as part of `pytest`, so it is in the gate.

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
