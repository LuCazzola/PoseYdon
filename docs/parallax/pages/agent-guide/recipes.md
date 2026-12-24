# Recipes

How to add each kind of thing this repo grows by. One recipe each; if a step is wrong or missing,
fix it here. The last four sections hold what the dataset tools decide, what the preparation decides, how to author a T-pose and how to look at a clip.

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
   A new registry gives its `base`, the class its components extend. Then `configure` takes a class that is not
   registered, and a config records it as `module:Class`.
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
   After step 4 built the rigs, a second run with `--feet` gives them `foot_joints`.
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
   `scripts/build_features.py` puts every stage-2 file under one folder instead, with a copy of each
   rig's `manifest.yaml` and `preproc.npz`, so `poseydon export --corpus <out>` writes BVH from it
   with no `--rigs-dir`.
   `poseydon export --rigs-dir <paths.rigs>` reads the rig folders from there, and without
   `--rigs-dir` from `<corpus>/rigs`. The motion verifier reads them from the `paths.rigs` of
   `configs/data/<name>.yaml`; a command-line override of it does not reach the verifier. The rest
   asset and rest mesh stay under `<paths.root>/cache/rigs/`. `--out-root` does not copy the rest
   asset, so an FBX or GLB export takes `--corpus <paths.root> --rigs-dir <out>/rigs`. Edit a
   manifest in `paths.rigs` and build again; the next build overwrites the copy, but one with
   `--stats-only` does not. The test suite reads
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

## What the dataset tools decide

Each tool's `--help` or docstring says how to run it and what it writes. This section holds the choices behind it.

- **`scripts/build_fbx_cache.py`** caches every node; which nodes are bones is decided later. An FBX key range runs from
  floor(start + 1e-3) to ceil(stop - 1e-3), as in UniMate. A GLB range is in frames at 30 fps, and an index with an
  `animation` column says which animations make each clip.
- **KingCobra** is read from repaired copies under `<paths.root>/cache/repaired/`; the raw files never change. All 12
  clips keep only the `A01` colourway. `walk.fbx` has no geometry, so it gets the mesh and skin of `run.fbx`: that file
  has the same material order, and the bones of `walk.fbx` plus a `Null` root. The texture repair of Cat and the material repair of
  KingCobra are left out, because they change neither skeleton nor skin.
- **`tools/build_rest_fbx.py`** on `truebones` carries the manifest's `rest_pose:`, a BVH, onto the FBX nodes. It does so
  through one clip that exists as BVH and as FBX (`data/truebones/fbx_clips.csv`). The two are one motion, up to one global
  similarity and one constant frame change per joint. The tool solves both, checks them on every frame
  (`CALIBRATION_TOL`), and uses the pair with the smallest residual. A pair needs a skin; one shorter than
  `MIN_PAIR_FRAMES` is used only when no longer one exists. Run a rig again when its `rest_pose:` changes: the build
  refuses a rest mesh made for another one. `unimate` takes the source FBX of the rest clip unchanged. `objaverse` takes
  the source GLB of the rest clip without its other animations.
- **`tools/build_joint_name_cache.py`** needs `transformers` (the `text` group), which training must never need. The
  reference trains with name embeddings on every forward pass. A run that declares `joint_names` stops when the cache is
  missing. A run that does not declare it trains a different model, with no warning: `MoDiffAE` skips the term.
- **`tools/write_objaverse_index.py`** needs rules because UniMate named its clips after Blender's actions, which a GLB
  does not hold. A clip goes to the take with its name, or with its name plus `_` and a node or skin name. Then it goes
  to the only take of a file with one clip. Then it goes to the unused take with the closest frame count that is not
  below its own: UniMate removed rest-pose frames, so its clip is never longer than the take.
- **`tools/write_unimate_manifests.py`** gives `extra_yaw_deg` 90 to a rig with `body_axis: true` (Anaconda alone). There
  UniMate's pair is head and tail, not left and right. UniMate turns that vector by -90 degrees about Y and then onto +Z,
  so the unturned forward `f` lands on +X. PoseYdon's `facing_quats` sends `f` to `Ry(extra_yaw_deg)` applied to +Z. The two
  agree at +90. In all 18 Anaconda clips, the head-minus-tail direction of frame 0 then has dot 1.0000 with +Z.

    `--feet PATTERN` adds `foot_joints`: the joints whose name matches the regular expression, in any case.

    - The names come from `<built>/<rig>/skeleton.npz`. `--built` defaults to the `--out` folder.
    - A manifest that names a removed joint stops the build with `ManifestError`.
    - A rig with no match, or with no `skeleton.npz`, has no `foot_joints`.
    - A pattern also matches a control joint such as `IK_LeftFoot`.
    - So first write the manifests, then build, then run the tool again with `--feet`.
    - The next training run reads the feet from the manifest, through `foot_contact` and the topology augmentation.
    - `skeleton.npz` and `stats.npz` stay the same.
    - A later run without `--feet` removes the feet.
    - The rule holds for a dataset with `reduce: []`. There, `names` are also the joints of the features.

    The command for Objaverse is:

    ```bash
    uv run tools/write_unimate_manifests.py \
      --index data/objaverse/clips.csv \
      --faces data/_raw/UniML3D/export/objaverse/face_joint_names.json \
      --skip data/_raw/UniML3D/export/objaverse/filtered_clips.txt \
      --cache data/objaverse/cache/fbx \
      --out data/objaverse/rigs \
      --feet 'foot|toe'
    ```

## What the preparation decides

The docstring of each stage says what it does and what it gives back. This section holds the reasons and the measured numbers.

- **The rest pose is authored** (`rest_source` in `src/poseydon/build/corpus.py`). No rule finds a neutral pose: a search for
  "idle" takes `__DeathIdle.bvh` of Lion. The declared file must still have the joints that most
  clips have. `__STILL.bvh` of Trex looks neutral, but has 66 joints against 78.
- **`rest_relative`** removes the turn that a Biped export puts on each joint, in every clip. That turn is constant, so it is
  not motion. `bone_relative` is the other convention, kept to compare the two; `configs/data/truebones_bone.yaml` lists it.
- **`promote_root`** exists because the root carries the path of the body. A root on the floor gives the path on the floor
  only; on the other rigs, the root moves with the body. That is two meanings for one feature. The promoted root can take
  the whole offset, because it is the one joint that keeps its translation after `enforce_rigid`.
  Of the 73 Truebones rigs, 14 have such a root in the BVH. The body is 0.7 to 6.5 bone lengths above it. Four more
  (Alligator, Anaconda, Deer, Goat) have a static node above the body in the FBX only.
    - The height of the root in the rest pose separates them: at most 0.005 of the character's height for the 14, and at
      least 0.189 for the other 59.
    - The manifest names every target. For 13 of the 14 it is the first joint that branches. The root of Tukan branches at
      once, so its target is another joint.
    - An offset below the root is no sign of a locator. Lynx and BrownBear have a correct root with a long bone to the spine.
- **`enforce_rigid`** is a stage, not a habit of the reader, because it removes real motion: about 10% of the character's
  size on raw Truebones. Features, the IK solver and the topology augmentations need constant bone lengths.
- **`face_axis`** turns the root only. A turn of the whole rig gives the same world motion, but changes every local rotation
  by that clip's own yaw. On Truebones, that put clips of one rig up to 179 degrees apart.
- **The facing of a generated clip** is the rest pose's (`PrepareChain.fit_rig`). With no turn at all, the joints above a
  promoted root land up to 1.7 character sizes away from the body.
- **`prune_unskinned`** decides as UniMate's `prune_skeleton_shared` does, with UniMate's values. No reason is recorded for
  the values. A leaf with no skin weight goes when one of these holds:
    - its name is a control name;
    - its rest offset is under `offset_eps` of the mean bone length, or it never leaves its parent's origin;
    - it moves more than `pos_var_eps` of the mean bone length from its rest offset (an IK stretch);
    - it never turns `rot_eps_deg`, and neither does its parent (`consider_parent_rotate`).

    A joint with one child has the same tests without the stretch, and its parent's turn does not count. Such joints go
    deepest first, one in each round.

- **A joint that `prune_unskinned` merges** gives its turn to its child, so nothing below it moves.
  Generated motion restored with the record of a clip of its own length takes the removed joints of that clip.
- **`fbx_cache`** builds the armature by rules fitted to UniMate's published joint lists. The largest tree wins, as in its
  `choose_main_armature`; the skin weight breaks a tie, as in its `prune_secondary_roots`.
    - UniMate reads the skin of the largest mesh on Truebones, and of all meshes on general assets. There, a rig with one mesh
      per part skins each part to its own bone.
    - When two joint sets have as many clips, the first clip in alphabetical order decides. A node with no bind pose uses its
      world transform at frame 0.
- **One bad rig or label file does not stop a build** (`build_all`, `build_index`). A crash on one rig once ended a build of 73
  rigs halfway. The label file is read per clip for the same reason: the index is written once, after all rigs. A manifest
  that does not load still costs the whole index.
## An authored T-pose

15 Truebones rigs have no usable vendor T-pose. `tools/tpose_author.py` authors a one-frame rest pose for each. It is
judged on the skinned mesh and on the skeleton:

- +Y up, facing +Z, the rig's right side at -X. Tail, torso and neck straight and parallel to the ground, head forward.
- Feet flat: every toe pad and the sole on the floor, no claw tip below the pads, no paw crumpled or twisted.
- Joints plausible, and the stance not overly flexed. The walk and idle clips show the animal's own stance.
- The skeleton symmetric to the pixel in the front and top views. Pose one side and mirror it. Pose a part per side only
  where the vendor mesh itself is asymmetric (the front paws of SabreToothTiger), and write that down.

### Steps

1. `uv run tools/tpose_author.py build Rig`, once per rig, with the FBX SDK. It writes the problem and the faces to
   `tmp/tposes4`.
2. `uv run tools/tpose_author.py ref OUT Rig __Walk.bvh 0` draws a clip frame: look at the natural stance and paws.
3. Write the config, `configs/tpose/<Rig>.yaml`, or start from the rig's entry in `RIGS`. Then pose it, and repeat on the
   renders: `uv run tools/tpose_author.py pose OUT Rig --paws LeftFrontPaw LeftHindPaw`. It writes the BVH, a sheet of the
   mesh, the paws close up, and the skeleton against its mirror.
4. Check with `paw` (one paw from four angles), `flips` (the axis flip per twin pair), `belly` (a twisted mesh) and `tree`
   (where the joints sit).
5. When the owner approves the pose, `uv run tools/tpose_author.py save OUT Rig` copies the BVH next to the clips. It
   checks the joint names and channels against a clip.

The saved BVH is the reference. A rig posed with an earlier version of the ops can differ slightly on a rerun.

### Config ops

The tool applies the ops in this order. Name joints on the LEFT side: the twin follows unless the op says otherwise.

| Op | What it does |
|---|---|
| `base: rule`, `base: bind` or `base: clip:<file>:<frame>` | The start pose: the rule base, the vendor bind or a clip frame. |
| `root_from_rule: true` | With a clip base: the root's own turn from the rule base. Without it the body can hang off the midline (Trex: 45 units). |
| `local_from_rule: [joint]` | A joint's turn on its parent from the rule base; what hangs below keeps its world turn. Check that the skin still hangs the right way. |
| `clip_local: {clip, frame, joints}` | Subtrees get their clip-frame turn relative to the parent (neck and head). |
| `sym_skin: [joint]` | A midline subtree yawed and rolled until its twin children, or its midline skin, mirror. |
| `clip_twist: {clip, frame, joints}` | Midline joints get the clip's twist and keep their bone direction (a lopsided belly). |
| `roll_to_bind: true` or `roll_to_bind: <clip>:<frame>` | Each midline joint rolled about its own bone until the up axis of its bind, or of a flat clip frame, points up. |
| `rotate: [[joint, axis, deg]]` | A turn of a subtree about a world axis: `x`, `y` or `z`. |
| `aim: [[joint, child, [x,y,z], (one)]]` | Points a bone along a world direction; the subtree follows. |
| `palms_down: [hand]` or `palms_down: [[hand, shoulder, (skin)]]` | The hand, or the arm from the shoulder, rolled about the arm until the fingers lie flat. `skin`: until the hand's skin is flat. |
| `level: [chain, ^chain, A>B]` | Straightens a chain parallel to the ground. `^` also levels the bone into it. `A>B` stops at B, which keeps its world turn. |
| `legs_down: [[root, end, (gap)]]` | The leg straight down, splayed only until the feet clear each other by `gap` (default 2% of the extent). |
| `mirror_skin: [limb]` | Right end joints turned until their skin mirrors the left's. |
| `stance_leg: {clip, body: [tail end, head end], legs: [root]}` | Each leg as at its own mid-stance frame of a clip, relative to that frame's body heading. An entry `[root, joint]` in `legs` names the joint the paw goes under. |
| `torso_pca: true` | The body pitched until its long axis is level. |
| `aim_pca: [[part, [x,y,z]]]` | A part turned whole until its skin's long axis points along a direction. |
| `level_pca: [limb]` | A limb tilted until its first PCA axis is level (pincers, claws). |
| `stance: {clip, feet}` | A foot oriented as in its own stance frame of a clip. |
| `plant: [[foot, axes, (lim), (one)]]` | A foot rocked about `x` or `xz` until most sole vertices touch the floor. |
| `aim_late` | Like `aim`, after the stance edits. |
| `clip_paw_body: [tail end, head end]`, `clip_paw: [[clip, frame, paw]]`, `clip_paw_forward: true` | A paw as in a clip frame where it is planted, corrected for heading. `forward`: yawed until its digits point ahead. |
| `mirror_legs: [limb or A>B]` | Right bones aimed at the mirrored left joints, the twist fitted to the skin. |
| `mirror_feet: [foot]` | The right foot turned to its skin mirror. |
| `mirror_rig: true` | Every right joint is the exact mirror of its left twin, `W_r = M W_l S`, with `S` the vendor's axis flip of the pair. Limb roots with offsets that do not mirror are aimed again. |
| `flat_toes: [paw]` or `flat_toes: [[paw, deg]]` | Each digit's base bone pitched level, or `deg` below level; the claw keeps its curl. |
| `fit_paw: [{paw, palm, all_phalanges, mirror, reg, digit_deg, pad_q}]` | The paw's turn and each digit's pitch solved on the mesh, until every pad rests on the paw's lowest point. `palm` and `all_phalanges` add those parts. `mirror` copies the result to the twin; without it, list both paws. `pad_q` 0.25: a toe lies along the floor, not on its tip. |
| `sym_skin_late: [joint]` | Like `sym_skin`, after the level, rotate and mirror edits. |
| `sym_hips: [[joint, wmid]]` | The joint's own turn solved so its twin children mirror, against `wmid` times its midline children leaving the midline. |
| `sym_chain: [joint, ...]` | A midline chain, root to tip: each joint yawed and rolled until each segment's skin mirrors itself. |
| `sym_roll: [joint]` | A midline joint rolled about its own bone onto its skin's mirror; nothing else moves. |
| `fit: [[upper, lower, axis, (sign), (foot), (back)]]` | A bend that brings this leg's paw to the floor the other legs set. With `foot`, a z-bend that keeps the paw's turn. |
| `plant_final` | Like `plant`, after the mirror: each side on its own, with a small limit. |
| `fit_one` | Like `fit`, this side only. |
| `ground: [limb]` | Legs tilted about their root until they touch the floor; the twin is mirrored. |

### Lessons

Each one cost an iteration with the owner.

- **A copied left rotation is not a mirror.** The 3ds Max Biped flips one local axis on every right joint. `mirror_rig`
  picks the flip from the child offsets, and from the bind pose when they tie. A wrong flip leaves the skeleton mirrored
  and twists the mesh by 180 degrees. Run `flips` when a mirrored paw looks different from its twin.
- **Look at the paws close up.** The sheet hides floating toes and claw spikes. A paw must rest on its true lowest point.
- **Take paws and fingers from the animal's own clips.** The vendor bind holds fingers 30 to 40 degrees off every clip.
  Start from a clip frame with all paws flat, then let `fit_paw` ground each digit.
- **A natural standing clip frame can be the base.** Then centre it (`root_from_rule`, `sym_skin`), level tail, back and
  neck, and apply `mirror_rig` and `fit_paw`.
- **Splay the limbs a little** when hands or feet meet at the midline. Keep a slight knee bend when a straight leg looks
  like a post.
- **The rolls of a straight chain are arbitrary in the rule base.** A snake looked straight while its mesh was twisted by up
  to 180 degrees. `belly` shows it, and `roll_to_bind` mends it.
- **Some vendor bones cross the midline** (the clavicles of Goat, the hip pivots of Trex). Leave them alone and start the leg
  edits below them.
- **A dewclaw is not a support.** `fit_paw` skips a digit that starts higher than 30% of the paw.
- **Some asymmetries cannot be posed away:** the upper-arm helper bones of Goat, the hips of Lion (3.5 units), the
  clavicles (2.5 units) and front paw meshes of SabreToothTiger. Write them down.

## Look at a clip

- `scripts/build_stage_samples.py` writes one clip per rig at every stage. `1_source` is an independent reference: open it
  beside `4_roundtrip`. They agree but for what the round trip loses by design
  ([the round trip](../user-guide/round-trip.md)). A vendor GLB is copied whole, with every clip it holds.
- `scripts/render_fbx.py` renders any FBX, also one PoseYdon did not write. The camera follows the character at a fixed
  reach, and the floor is a checkerboard, so travel shows. The framing is the stick-figure renderer's own
  (`src/poseydon/io/framing.py`), not a copy: a copy could drift with the whole test suite green. It uses EEVEE and never
  falls back to Cycles, because a path tracer in a preview would use every core of the machine.
