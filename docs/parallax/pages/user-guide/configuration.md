# Configuration

Code: `src/poseydon/config.py`, `src/poseydon/core/registry.py`, `src/poseydon/core/skeleton.py`, `src/poseydon/training/build.py`, `configs`

## Every component is a registered name

Each config slot that builds an object names a registered class by `type:`. The rest of
the entry becomes its arguments, as in mmengine's `build_from_cfg`
(`src/poseydon/core/registry.py`). An entry that sets no argument may be the bare name,
read as `{type: <name>}`. `features.blocks` lists bare names only,
and `losses:` maps each name to its weight. `conditioners:` is a `type:` slot:
`[{type: topology, max_path: 3}, tpose]` builds `topology` with its own hop cap, which
must equal the model's `max_path`, and `{type: joint_names, cache: <file>}` points at another
embedding table. Batching needs no configured instance: `Conditioner.collate` is a classmethod
(`src/poseydon/data/collate.py`). The default for `cache` is
`JOINT_NAME_CACHE` in the corpus's own `cache_dir`, so `<paths.root>/cache/joint_names_t5.npz`. It is read
on the first clip and built per corpus by `tools/build_joint_name_cache.py --corpus <paths.root>`, which cleans
each name with the rig-specific rules of `configs/text/t5_joint_names.yaml` (`--rules`): the reference's prefixes
to strip and tails to trim. `reconstruct:` in `configs/sample.yaml` is a `type:`
slot of `RECONSTRUCTORS`: `{type: positions_ik, learning_rate: 0.2}` sets the solver's own
arguments, and an argument a reconstructor does not take (`iterations` on `fk`) fails when the
config loads. It defaults to `null`, which takes the reconstruction the checkpoint's recipe
records. Each slot has
its own registry, so short names only need to be unique within that slot. The registry
generates each class's config dataclass from its constructor signature. In a `type:`
slot, an unknown key or an unknown type fails when the config loads; values are coerced
rather than checked, so a `str` field takes anything, `null` passes for any field, and an
unannotated constructor argument takes any value. Bare names in `features.blocks`
and `losses:` fail only when the object is built.
`poseydon list [kind]` prints every registry and the names in it (`registries()` in
`src/poseydon/cli.py`), and `--custom_imports <module>` (repeatable) imports a module first; a kind it does not have exits 2 and names the kinds it has.

A config's `custom_imports` (top level and `data`) are imported before it is decoded, so
a user can register a class of their own and name it the same way, without editing the
library. One module given on the command line (`--custom_imports my.module`) is read as a
list of one. `test_stage1_survives_a_broken_rig` (`tests/test_roundtrip.py`) runs stage 1 with
a prepare stage and a clip filter (`clips:`, the `CLIP_OPS` registry) registered by a module
outside the library, named only through `--custom_imports`, and checks the clips it wrote
went through the stage, and that the clip the filter drops is not written but listed, with
the filter's reason, in `<paths.root>/dropped.json`. The same test builds with `paths.rigs`
away from `<paths.root>/rigs`, then exports one of those clips with `--rigs-dir` pointing at that
folder and checks it equals the export from the default build. It also checks that the `ground`
stage that `chain_for` builds with a corpus root finds the rest mesh under that root, not beside
the manifest. The `quickstart-user-model` case of `test_wheel_outside_the_checkout` (`tests/test_quickstart.py`) does the same from the installed
wheel for a model, a prepare stage and a clip op, all registered by one module beside the run: `prepare`
runs the stage and the clip op, `train` and `sample` the model. `sample` needs the same `--custom_imports`
as `train`: the checkpoint's recipe does not record them. `poseydon export` and `poseydon list` take
`--custom_imports` too: `export` rebuilds the clip's prepare chain, and `list` then prints the module's
components beside the library's.

Configs are draccus dataclasses (`src/poseydon/config.py`: `TrainConfig`, `SampleConfig`,
`CorpusConfig`) filled from `configs/train.yaml`, `configs/sample.yaml` and
`configs/build.yaml`, which pull in one file per group with `!include`. Overrides are
`--key value` on the command line, applied in this order: a group name swaps the whole
block for its file (`--data unimate` reads `configs/data/unimate.yaml`); a changed
`.type` clears the block's other keys; on a group block it then loads the group's one
file with that `type:`, so `--model.type anytop` is `--model anytop`
(`configs/model/anytop.yaml`). A type no file has, such as a custom component, starts
from its constructor defaults, and two files of one type is an error naming both;
then dotted values set single keys (`--data.loader.batch_size 32`).
`poseydon train --print-config` shows the result. The folder is the working folder's
`configs/`; where there is none, an installed wheel reads its own copy (`pyproject.toml`
packs `configs/` into it as `poseydon/configs`), and `--config-dir` names another. `tests/test_config.py` decodes every
file of every group (all but `configs/verify/`, which has its own loader) in each command
that includes the group, so a renamed field fails in the gate even for a dataset whose
files only the owner's machine holds. A dataset is one file under
`configs/data/`, and it reads top to bottom as the life of one clip: `paths`, `source`,
`prepare` (stage 1), `clips`, `reduce` and `labels` (stage 2), `corpus` (where stage 2 finds the
prepared clips), `filter`, `loader`. The order is not quite the run's: stage 1 applies the `clips`
ops that work on the source clip (head trim, fps halving) before `prepare`, and the rest on the
prepared clip after it (`scripts/process_dataset_truebones.py`). A variant
starts from `<<: !include truebones.yaml`, a shallow merge, and overrides below it.

## Per-character facts live in manifests, named by joint

Facts the reference kept as Python literals (facing joints, foot joints, taxonomy) are
per-rig YAML here: `data/<dataset>/rigs/<Rig>/manifest.yaml`, read by
`SkeletonManifest`. Joints are named, never indexed, so a re-exported rig fails loudly.
Contact thresholds (`max_height`, `max_speed`) come from the dataset's `labels.contact` as a
default: a manifest may set its own `contact:`, which wins (`SkeletonManifest.load` fills only the
keys a manifest leaves out, `src/poseydon/core/skeleton.py`).
A manifest also declares the rest-pose clip, the up axis, an optional `promote_root`, and
which vendor file is authoritative for skeleton, motion and surface (`authority:`,
`artifacts:`).

Adding a character is therefore a data change, which matches the owner's rule in
`.skills/meridian/RULES.md` (P7) to keep what a character or dataset needs in data and configs.

## A blacklist that matches nothing is an error

`filter.blacklist` in a dataset config drops rigs or clips before anything reads the
index. An entry that matches nothing raises an error. The config comment gives the
reason: a misspelled name that quietly matched nothing would train the very clips it was
written to exclude.

`filter.blacklist.files` lists skip-list files instead (one `Rig` or `Rig-Action` first on
each line, as UniMate's filtered-clips and filtered-objects lists, which ship with its export). A line of such a
file that matches nothing is passed over, because the list was written for another build of
the corpus; a file that matches nothing at all is still an error. `configs/data/objaverse.yaml`
uses it: every asset is built, and UniMate's two lists keep their clips and rigs out of
training only.
