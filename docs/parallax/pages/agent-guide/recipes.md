# Recipes

How to add each kind of thing this repo grows by. One recipe each; if a step is wrong or
missing, fix it here.

## A component in an existing slot

This covers features, losses, models, processes, samplers, controls, operations,
conditioners, augmentations, windows, IK terms and solvers, clip ops, sources, prepare
stages, reduce rules and judges.

1. Write one class against the slot's base, in the package that owns the slot (see the
   [Map](map.md)). Order the class body as every class here: docstring, class attributes and fields,
   constructors (`__init__`, `__post_init__` and a classmethod that returns the class), properties,
   public methods (`__call__` and its like among them), private methods.
2. Register it under a short name:
    - **Prepare stages and reduce rules** register themselves when a subclass declares
      `name` (`PrepareStage.__init_subclass__` in `src/poseydon/build/prepare.py`,
      `ReduceRule` in `src/poseydon/features/reduce.py`). A prepare stage also declares
      its `scope` (rig or clip), its `after` ordering and an `invert`.
    - **Everything else** uses the registry's decorator, for example
      `@LOSSES.register("my_loss")`.
3. Make sure the module gets imported. Inside the library, import it from the
   package's `__init__.py`, as `src/poseydon/losses/__init__.py` does for its terms.
   Outside the library, list the module under the config's `custom_imports:`.
4. Name it in config: `type: <name>` in slots that take arguments (`conditioners:` is one;
   an entry setting none may be the bare name), the bare name in `features:`, and
   `<name>: <weight>` under `losses:` (built with no arguments, `src/poseydon/training/build.py`).
   A conditioner's `collate` is a classmethod: a batch is put together with no instance at hand.
   `poseydon list` shows every registry; a new one joins it in `registries()` (`src/poseydon/cli.py`), or `tests/test_rules.py` fails.
5. A loss also declares the feature blocks it needs; a spec without them fails at the
   first training step (`LossTerm.validate` checks the names, not the space).
6. A judge has no config slot: `poseydon judge` runs every registered one. It is a frozen
   dataclass over `Judge` (`src/poseydon/judge.py`) with one field, `threshold`. Set `unit`
   when its value is not in bone lengths. Set `fails_below` when a value under the threshold
   fails, also if it overrides `passes`. Give it a break in `BREAKS`, which `test_judges`
   (`tests/test_quickstart.py`) reads. A new judge needs a new calibration of each file in
   `configs/judge/<dataset>.yaml`; until then it runs at its default. To write one:
   `uv run poseydon judge --calibrate --corpus data/<dataset> --out configs/judge/<dataset>.yaml`.

## A rig in an existing dataset

1. Put the vendor files under `<paths.raw>/source/<Rig>/`, where `paths.raw` is set in the
   dataset config (`truebones`, `truebones_bone` and `unimate` set `raw: data/_raw/truebones`;
   `objaverse` sets `raw: data/_raw/objaverse`, its GLBs under `source/glb`; the two synthetic
   corpora set their own). An `fbx_cache` source takes each file's path from the clip CSV,
   relative to `<paths.raw>/source` (`fbx_index` in `src/poseydon/build/sources.py`). They are
   licensed: never commit them.
2. Write `data/<dataset>/rigs/<Rig>/manifest.yaml`. Name joints, never index them (the
   loader refuses a number, and `tests/test_rules.py` loads every tracked manifest), and
   copy a similar rig's manifest for the keys (facing pairs, `foot_joints`, `rest_pose`,
   `up_axis`, `promote_root`, `authority`, `artifacts`). UniMate manifests are generated
   by `tools/write_unimate_manifests.py`, not written by hand.
   A rig with no left and right (a plant, a machine part) says `facing: null`: it is then
   never turned to face an axis. An empty `facing:` mapping is still an error, so a forgotten
   pair cannot pass for one.
3. For an FBX source (`fbx_cache`), add the rig's clips to the dataset's clip CSV, then
   run `scripts/build_fbx_cache.py --data <dataset> --species <Rig>` and
   `tools/build_rest_fbx.py --data <dataset> <Rig>`, both with `uv run` and the FBX SDK
   (`uv sync --group fbx`). The first defaults to `--data unimate`, so pass the dataset.
   A `.glb` source goes through both scripts without the SDK
   (`configs/data/objaverse.yaml`): its rest asset is `rest.glb`, which
   `poseydon export --format glb` writes onto. The verifier judges it without the SDK too
   (`scripts/verify_motion.sh --data <dataset> --rig <Rig>`).
4. Run stage 1, then stage 2, for that rig:
   `uv run poseydon prepare --data <dataset> --rigs <Rig>`.
5. Run the round trip on it:
   `uv run pytest -q tests/test_roundtrip.py --dataset <dataset> -k <Rig>`
   (BVH, plus the rig's FBX or GLB; FBX only when the SDK is installed).

## A dataset

1. Add `configs/data/<name>.yaml`. Read `configs/data/truebones.yaml` top to bottom; a
   variant can start from `<<: !include truebones.yaml` and override keys below it, as
   `configs/data/truebones_bone.yaml` does.
2. Give it `paths`, a `source:` (`bvh_files` or `fbx_cache`, or a new source per the
   first recipe), a `prepare:` chain, and the `labels`, `corpus` and `loader` blocks, which
   `DataConfig` requires (`configs/data/unimate.yaml` copies them from Truebones). A `reduce:`
   list (default empty), a `filter` block (default: an empty blacklist) and `clips:` filters,
   which trim or drop clips in stage 1 (default none), are optional.
3. Manifests go to `<paths.rigs>`, then follow the rig recipe for every rig. The test
   suite takes `--dataset <name>` and reads `data/<name>/index.jsonl`, so keep
   `paths.root` at `data/<name>`. Stage 1 writes `preproc.npz` and
   `<paths.rigs>/<Rig>/report.json` (`src/poseydon/build/run.py`). Stage 2 writes `skeleton.npz`
   and `stats.npz` to the same `<paths.rigs>/<Rig>/` folder and the index to `paths.index`, which
   training reads (`src/poseydon/build/pipeline.py`). Clips go under `paths.root`. `--out-root` of
   `scripts/build_features.py` puts every stage-2 file under one folder instead.
   `poseydon export --rigs-dir <paths.rigs>` reads the rig folders from there, and without
   `--rigs-dir` from `<corpus>/rigs`. The motion verifier reads them from the `paths.rigs` of
   `configs/data/<name>.yaml`; a command-line override of it does not reach the verifier. The rest
   asset and rest mesh stay under `<paths.root>/cache/rigs/`. A corpus built with `--out-root`
   keeps `preproc.npz` in `paths.rigs` and `skeleton.npz` under `<out>/rigs`, so `export` cannot
   read it yet. The test suite reads
   `data/<name>/index.jsonl` and `data/<name>/rigs/`, so a dataset it tests keeps both paths at
   those defaults.

## A library package or module

1. Add the code under `src/poseydon/`. A new package's `__init__.py` declares `__all__`: the names, or the submodules, that callers use.
2. Add or extend its API page:
   `docs/parallax/pages/api/poseydon/<pkg>/index.md`, with a `::: poseydon.<pkg>`
   line plus one `:::` line per module, listed under the `API` section at the end of the nav in `docs/parallax/mkdocs.yml`.
   `docs/parallax/mkdocs.yml` is in pulsar's `[protect]` list, so a scheduled agent cannot add the line:
   it moves the issue to `ready-for-human`.
3. Add a row to the [Map](map.md). `docs/parallax/tools/check_docs.py` fails on a missing
   stub.
