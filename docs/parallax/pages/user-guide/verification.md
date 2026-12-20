# Verification

Code: `tests/test_roundtrip.py`, `tests/test_quickstart.py`, `tests/test_cases.py`, `tests/synthetic.py`, `tests/synthetic_glb.py`, `tests/test_verify.py`, `tools/verify`, `tools/verify/blender_read.py`, `scripts/verify_motion.py`, `scripts/verify_motion.sh`, `configs/verify`

The checks below are tooling. They judge the library's output against something the
library did not produce.

## The round-trip test compares against the raw source

`tests/test_roundtrip.py` takes every clip in one dataset's `index.jsonl` (the clips training
reads, so a one-frame rest pose is left out) through the reduction
leg and the features leg, writes a file, and compares that file with the **raw source**
read through the dataset's own `source:`. The docstring calls the raw source "the one
reference the pipeline did not produce". It asserts exactly what the trip promises and
leaves out what is lost by design (see [The round trip](round-trip.md#what-the-trip-loses-by-design)).
There is one test per clip, so `-k Rig/action` narrows a run.

## Two corpora made in code stand in for the licensed ones

The real corpora are licensed, so CI cannot hold them. The round-trip test runs there on two corpora
written by the tests themselves, neither through `poseydon.io`:

- `synthetic` (`tests/synthetic.py`): two rigs as BVH text, through Truebones' preparation and
  reduction lists. One is Z-up with a zero-length child of the root; the other has a locator above
  the body and a joint that never moves.
- `synthetic_glb` (`tests/synthetic_glb.py`): skinned GLB rigs, through the `prepare` and
  `clips` lists of `configs/data/objaverse.yaml`, inherited untouched, and Truebones' `reduce` list.
  Its own are the paths, the `reduce:` list, the whole `source:` block (Objaverse's settings with its own clip index and cache), an empty blacklist and a smaller loader (`configs/data/synthetic_glb.yaml`). This is the corpus on which the mesh round trip
  (`test_round_trip_mesh`) runs without the FBX SDK.

`synthetic_glb` is one rig and one walk plus variations, each a property of real assets with a
declared outcome. `test_each_variation_ends_as_declared` (`tests/test_cases.py`) holds the pipeline
to it:

| Variation | Declared outcome |
|---|---|
| a clip past 200 frames | exactly 200 frames in the index |
| a clip still before and after it moves | the moving frames, within 2 (the only row with a tolerance) |
| one take split over two animations | one clip of the take's length |
| a clip in which nothing moves | dropped by `trim_static` |
| a clip that barely moves | dropped by `low_activity`, except on the rig two centimetres tall: its walk keeps its length, so it is large for that rig and the clip is kept whole |
| a root that jumps between two frames | dropped by `jump` |
| a rig left with 3 joints | absent from the index, recorded among the corpus's dropped clips as `3 joints outside [8, 150]` (the `joint_range` filter; the record does not name it) |
| a root, a mid-chain joint and a zero-length leaf no vertex follows, each with a bind turn | removed by `prune_unskinned` as `root`, `passthrough` and `leaf` |
| a clip in which that root turns and travels, carrying the trajectory, and that mid-chain joint holds a turn off its bind | kept whole, and the same three joints removed as the same kinds |
| a skinned zero-length leaf that turns, as Bear's `NPC_*Arm2_ForearmTwist2` does | kept by the reduction, which removes no joint of any rig; every joint a vertex follows reaches the model view |

The rigs also carry an armature scaled to centimetres, nodes stored out of hierarchy order, a skin on
two meshes, a mirrored and unevenly scaled armature given as a matrix, a channel that drives no node,
a manifest with no facing pair and one with an extra yaw, and a rig two centimetres tall whose walk
goes over a metre, as Objaverse's smallest assets do; these have no row because the round-trip test is
what judges them.

Neither corpus reads an FBX file, grounds a rig on its mesh or builds a Truebones rest asset, so
those paths are judged only where the real corpora are.

## The quickstart test checks the way back that generated motion takes

`test_quickstart` (`tests/test_quickstart.py`) runs on the `synthetic` corpus only, and skips on any
other `--dataset`. `tests/synthetic.py` writes that corpus's raw BVH files as text, without `poseydon.io`, so the
reference is again a file the library did not produce.

`test_quickstart` runs once per registered model (`MODELS.names()`) and has four parts:

- **Real clips, sent back as if generated.** Each indexed clip of each rig is normalized,
  denormalized, rebuilt by forward kinematics on the rig's reference clip, saved, and exported with
  `poseydon export --representation source` and no `--facing-from`. The file must have the raw
  source's joint names, hierarchy, channels, offsets and frame time, and at most one frame fewer
  (the source is cut to the file's length before the comparison). The joints the corpus stretches
  (`Joint.stretch` in `tests/synthetic.py`, the Biped's `Head`) are first held at their offset in the raw
  source, since a generated clip has no record of a clip's own joint translation. Its joint positions are fitted to the raw source's with one
  similarity transform, and must then lie within `TOL` (1e-5) of the rig's extent, with a scale
  within `TOL` of 1, the up axis left in place and no shift along it. A turn about the up axis and
  a horizontal shift therefore pass, each clip with its own: nothing records a heading or a place
  for a generated clip. Joints the rig record holds fixed (`RigRecord.fixed`) are left out of the
  comparison. Rotations are not compared, so a twist that moves no joint passes. Without the FBX SDK,
  the test also exports a clip as FBX onto a copy of the corpus whose rig has a `rest.fbx` rest asset,
  and requires exit code 2 and one line naming the Autodesk FBX SDK, `pip install` and
  `uv sync --group fbx`.
- **A retarget.** A model with an `encode` retargets Biped's `walk` onto Quad with `poseydon retarget`, once
  with the recipe's reconstruction and once with `--reconstruct.type fk`, and the file records which. The
  default run's clip is exported with `poseydon export` and checked like the generated sample below, at one
  frame fewer than the raw clip (a velocity costs one).
- **A blend.** After training, two clips of each rig (`walk` and
  `turn`) are cut to a common length and encoded with the trained checkpoint. `Blend` with a
  `linear` schedule then cross-fades them through the sampler, in 4 steps. The output must have the
  clip's shape and be finite. The `Blend` call's output is not exported, and nothing judges it. A model with no
  `encode` (AnyTop) has no semantic latent to blend, and `Blend.run` must raise a `TypeError` on it.
  A model with an `encode` then blends through `poseydon sample` with the operation in the config,
  Biped's `walk` into Quad's `hop` sampled on Quad, and both samples must have 16 finite frames. The first sample is exported with `poseydon export` and checked like the generated sample.
- **The model's own output.** The model trains for the 5 steps of `configs/trainer/debug.yaml`. First
  `poseydon sample` in-betweens Biped's `walk`,
  holding its first and last 4 of 16 frames, in 4 sampler steps. The held frames' joint
  positions, each taken relative to the root, must lie within `HELD` (4e-2) of the clip's extent
  from the clip's own, rebuilt the same way. They measure 9.9e-3 (`anytop`); held frames left noised to the
  last step's level measured 9.5e-2, and holding no frame measures 0.19. Nothing here judges
  whether the motion is good. The in-betweened file is exported with `poseydon export` and must have the source
  rig's names, hierarchy, channels and offsets, 16 finite frames, and no translation on a joint other than the
  root. A model in `CANNOT_GENERATE` must refuse the in-betweening with the generation's `KeyError`. Last the
  model samples 16 frames in 4 sampler steps on each rig, and each sample is exported and checked the same way.

`modiffae` is listed in `CANNOT_GENERATE`: the test requires `poseydon sample` to raise a
`KeyError` naming the `clean_motion` conditioner, for the in-betweening and for the generation, then reports
an expected failure after the generation's. It fails once `modiffae` in-betweens or generates, and on any error
before that call.

`test_generated_glb` (`tests/test_quickstart.py`) runs once per model. It builds `synthetic_glb`, trains a few steps
on it, generates 16 frames on Critter (a model in `CANNOT_GENERATE` retargets Critter's `Carried` onto Mite instead),
and exports with `poseydon export --format glb` onto the rig's rest asset. The file read back must have the source
GLB's node names, parents and the frames asked. It runs in the default `--dataset synthetic` run and builds the GLB
corpus itself.

Training runs with `WANDB_MODE=disabled`, so a machine with a wandb key logs no run.
The test's `train` call runs with a wandb key set and `wandb` hidden from import, and must finish and
say on stderr that it trains unlogged; after it, with the key still set, `build_logger` must return a
`WandbLogger` when the `wandb` package is installed, and None with the same line when it is not
(CI syncs without the `train` group, so it checks the second).

`test_wheel_outside_the_checkout` needs no corpus and runs under any `--dataset`. It builds the
wheel, installs it without its dependencies into a fresh environment and runs it from an empty
folder; the dependencies are the test environment's own (`PYTHONPATH`), so the ones the wheel
declares are not checked. The built wheel's `METADATA` must hold the readme (`README.md`, as Markdown), the licence `Apache-2.0` with `LICENSE` in the wheel, and a `Project-URL` for the repository and for the docs site. Every `src="..."` in the readme must be an absolute `https://` URL, because a package index renders the readme without the repository's files. With `POSEYDON_WHEEL_DECLARED_DEPS=1`, one more case,
`quickstart-declared-deps`, installs the wheel with its declared dependencies alone, at the versions
of `uv.lock`, and runs the whole quickstart with no `PYTHONPATH`, with a
wandb key set and no `wandb`, so `train` must say it trains unlogged. It downloads torch
and the CUDA wheels, so `gate` leaves it out; it is meant for the nightly run on the owner's machine.
`poseydon list models` and `poseydon train --print-config` must exit 0:
the empty folder has no `configs/`, so the second reads the copy the wheel carries. So must
`poseydon prepare --data synthetic`, on the synthetic corpus's raw files and manifests written into
that folder: its index must hold exactly the corpus's moving clips (`CLIPS[1:]` on each rig), each
with its file. The whole quickstart must run there too, from the same raw files: `prepare`, then
`train` for the debug trainer's steps, `sample` of 16 frames on the first rig (`Biped`) and
`export` back onto it, each command exiting 0. The exported BVH must have that rig's joint names,
hierarchy and the 16 frames. The same four steps run once more as Python, through
`poseydon.api` (`prepare`, `train`, `sample`, `export` on configs from `poseydon.config.load` with
the same overrides), and their BVH must pass the same checks. A third time the commands run
with a model of the user's own: a module `mine` written into the empty folder registers `mine`
(an `AnyTop` subclass) in `MODELS`, and `train` and `sample` name it only through
`--custom_imports mine --model.type mine`. Its `forward` notes the command it runs under, and
both `train` and `sample` must be noted, so a run that built a library model in its place fails;
the same module registers a prepare stage `mine_stage` that fits nothing (its `fit` is the default, so `export` must accept a stage with an empty record) and a clip op `mine_filter`, which `prepare` names through `--data.prepare` and `--data.clips` and which must note `prepare`; `export` and `poseydon list` get `--custom_imports mine` too, and the list must print `mine`, `mine_stage` and `mine_filter` under their kinds beside the library's names;
the BVH passes the same checks. A command that still reads a file from the checkout fails here.

Real clips stand in for generated ones in the first half because a model's own output has
nothing to be compared with, as the docstring of `tests/test_quickstart.py` says.

## The motion verifier judges FBX output against the vendor rig

`scripts/verify_motion.py` builds the stage files of one round trip (`build`), judges them
(`judge`), or judges a single FBX or BVH (`file`). It writes `<run>/report.json` and `<run>/report.txt` and
exits non-zero unless every judged check is `PASS` or `ALLOWED` (side checks, C6 today, are left out). A `NOT RUN` line counts against
that (`tools/verify/checks.py`, `tools/verify/report.py`). `scripts/verify_motion.sh` runs
the whole sequence: building with the FBX SDK (`uv run`), reading in Blender
(`third_party/blender`, or `$BLENDER`), then judging. The console gets one short line per check (`Report.summary`); `<run>/report.txt`
keeps every line in full.

`build` does not re-run stage 1 or stage 2. It reads the rig's prepared clip, `preproc.npz` and `skeleton.npz` from
disk and runs the rest live: the reduction applied, the restore, the placement, the writers and the readers. A change to
the `prepare:` chain's forward code or to which joints the reduction keeps is therefore judged only after that rig is
rebuilt; until then the old corpus is judged and passes (a facing fit turned 20 degrees left Goat `PASS`, 2026-11-09).
Each built run's report says so under `run.corpus`, with the two files' dates. The rig's rest asset must also name the
vendor file it came from (`rest.npz:source_fbx`, written by `tools/build_rest_fbx.py`): an asset built before that
record existed stops `build` with a `LookupError` naming the tool.

`build --data D --rig R [--clip C] [--smoke] [--all-frames] [--floor] [--out DIR]` writes `<out>/<Rig>__<clip>/`: the stage
files, the `5_zero` file and `<run>/case.json` (paths, sampled frames, the vendor file's frame for each through the clip's recorded
window, SHA-256 of each file, git commit, host). `--smoke` builds the rigs `configs/verify/verify.yaml` lists (and its `extra`
clips) for `truebones` and `unimate`, a list written in `scripts/verify_motion.py`, or for `--data D` alone. `--floor` replaces the stages by the source clip written onto the rest
asset with no preparation, to measure the float floor (judged against the source itself, but for the writer's node scale and
held joints). `judge` refuses a file whose hash changed since `build`. `file` takes absolute paths or paths relative to the
checkout root (`--case-only` writes the case without judging; the shell script uses it so the judge runs after Blender). Settings and the
smoke set are in `configs/verify/`; `allowances.yaml` and `limits.yaml` are the owner's. A verdict is `FAIL` over `NOT RUN` over
`ALLOWED` over `PASS`; a check that cannot apply by construction is listed under `run.not_applicable` with its reason instead of
`NOT RUN`, and information that is not a judgment (a vendor file disagreeing with the rig's reference, `run.vendor_disagreement`)
is printed in `<run>/report.txt` and never changes the verdict. An allowance (`{check, joint, file, budget, reason}`, listed per rig and per clip) turns a `FAIL`
inside its budget into `ALLOWED`, and only on lines whose `where` carries the same `joint` and `file`; C2a takes none.
`joint` and `file` are compared only when the entry sets them (`apply_allowances` in `tools/verify/report.py`),
so an entry without them allows every `FAIL` line of its check, on that rig and clip, within the budget.

**C1, inventory.** Nodes, hierarchy, meshes, skin clusters, binds, materials, textures, units, up axis, fps and frame range of
each file against the rig's reference skin (`inventory_tol`). A clip's frame count is held to its recorded window over the vendor
keys. The `5_zero` file is one pose, so C1 reads it without timing. Features the reader does not support are `C1:unsupported`
(`NOT RUN`). Blind spot: anything outside the inventory (a custom property, an animation curve's interpolation).

**C2a, skin.** Each stage file's own skin against the reference skin, both driven by that file's joints (`skin_tol`, floor
measured beside it). It takes no allowances. Blind spot: a wrong pose is not seen, both sides move together.

**C2b, fidelity.** The returned `4_roundtrip` file against the source clip with each lossy stage's loss law applied
(`tools/verify/laws.py`). `C2b-untraced`, file against that expected pose, is the verdict: vertices (else joints) and joint
positions within `untraced_tol` of rig extent, joint world rotations within `untraced_rot_tol`, each reported apart.
`C2b-traced`, source against expected, is the loss the laws explain; it is shown and never judged. Its note and `by_stage` field name the source of that loss: what each law adds on the one before it, in the order the laws apply (`enforce_rigid` last), then `node_scale` for the node scale the writer gives. `C2b-rest` holds the rest
inputs the laws read (bone lengths, node scales) to the vendor file's bind, and runs even when a law is missing. A lossy stage
with neither law nor lossless declaration makes `C2b-untraced` `NOT RUN`: the fix is a law, not a tolerance. The expected pose is
computed from pipeline records (idea `s8ia`), so the evidence is `independent` only up to those inputs. `4_roundtrip` is restored
with the clip's own record, so where the rig's `preproc.npz` holds `enforce_rigid`'s per-clip `dropped`, the `enforce_rigid` law
keeps every joint rig cleanup did not remove at its own offset in the source from its nearest such ancestor, not at the rest offset.
The `prune_unskinned` law ends the removed roots where the skeleton ends (`source_names` from the record), so a node above
the skeleton (a GLB's scene nodes) is no parent of theirs.
C3's placed files hold the prepared clip, whose bones are rigid, and keep the rest offset.

The laws model the FBX writer, which gives each node the asset's world scale, so a joint's frame is its rotation. A GLB
keeps each node's local scale instead (see [the round trip](round-trip.md)): under an unevenly scaled or mirrored parent a
node's world frame carries a shear that changes as the parent turns. `SourcePose.local_scale` switches the laws to that
writer: a frame is the node's whole linear part, `node_scale` gives each joint the asset's local scale under the parent the
laws left, and a rigid bone still turns with the polar rotation of its parent's frame (the x axis taken off a mirrored
one), as the pipeline's restored clip has no scale. The verifier reads no GLB yet; `test_round_trip_mesh` holds the GLB
it writes on `synthetic_glb` to these laws, joint by joint.

**C3, canonical files.** The `2_prepared` and `3_model` files (written in canonical space) against the source with the same
laws, the model stage adding the reduction's. ONE similarity is fitted for the whole clip from the expected skin vertices to the
file's; `C3-shape` is the residual, judged like C2b-untraced. `C3-placement` (`pipeline`) compares the fit with the `space`
`RigRecord.placement` recorded: scale ratio (`placement_scale_tol`), rotation in degrees (`placement_rotation_deg`), offset as a
fraction of extent (`placement_offset_tol`). It checks that a file sits where the record says; a wrong record moves
`4_roundtrip` off the source, which C2b catches.

**C4, rest pose.** The `5_zero` file (identity rotations on the rig's offsets, placed by `RigRecord.placement`). `C4-mesh`
(`pipeline`: the reference is `rest.npz:rest`, built from the manifest's rest pose): the file's skin under its joints against
the same skin under that rest pose, one fitted similarity, judged like `C3-shape`. `C4-placement` (`pipeline`) compares that
fit with the recorded placement. `C4-joints` is the independent leg: the zero file's joints against the manifest's `rest_pose`
BVH, after one fitted similarity, within `untraced_tol` (`derived` for an authored BVH, `independent` for a vendor file kept
unchanged; `NOT RUN` where the manifest has none); positions only, so a rotation that leaves every joint in place is unseen.
`C4-pose` (`pipeline`): up +Y, facing +Z (within `zero_facing_deg`) and grounded (within `zero_ground_tol` of extent), per the
manifest's own definition; a part the chain does not declare is named and left out. A chain without `rest_relative`
(`--data unimate`) has no rest at identity: C4-mesh, C4-placement and C4-pose are listed under `run.not_applicable`, and
C4-joints still runs when the manifest declares a `rest_pose` (else it is listed too). Symmetry lines are below.

**C5, sanity without a reference** (the `4_roundtrip` file, or the `file` run's). The rig's reference skin driven by the file's
joints, so limits and file share one bind. `C5-range` (how far a joint strays from the skeleton's centroid, as a fraction of
rest extent, every key; a joint the file holds by structure, `RigRecord.fixed`, is left out of the joints and of the
centroid, in the file and in the vendor clips alike, because the body travelling away from a ground locator held at
rest is `promote_root`'s traced loss), `C5-stretch` (worst edge length ratio against the bind mesh), `C5-area` (same for triangle areas) and
`C5-bone-distance` (change of a vertex's distance to its dominant bone, fraction of mesh extent), over `n_frames` sampled
frames. The limit is the largest value across the rig's vendor clips times `stretch_margin` (`derived`), cached under
`tmp/verify/limits/<data>/<rig>.json` and re-measured when its stamp changes. Blind spots: only gross faults; a 30 degree knee
error or a 90 degree twist moves none of the four, a short edge a vendor clip stretches widens the limit, and a rigid subtree
turned whole keeps `C5-bone-distance` (a flipped limb fails stretch and area, not that line). `C5-joints` (`derived`) judges only
the degrees of freedom (swing, |twist|, speed) whose vendor maximum is below `joint_unused_deg`: `FAIL` when the file exceeds
`joint_floor_deg`; the rest are reported in the note, never judged, so a bend on a degree of freedom the rig uses is unseen.
A rig with no unused degree of freedom lists `C5-joints` under `run.not_applicable`. `C5-stability` (`pipeline`): the file read
back like a vendor clip and prepared again with the rig's chain, against the generator's clip (`build`: the corpus clip;
`file`: `--clip C.npz`, else `NOT RUN`) after one fitted similarity, within `stability_tol`. Joint positions only; bone lengths
come back from the rest asset on reading, so a wrong one is unseen.

**C6 is a side check.** Blender's FBX importer is a second opinion, not the truth (it disagrees with the SDK on vendor files, below), so
every C6 line keeps its status in the report, marked `(side, not judged)`, and never enters the verdict or the exit status
(`Check.side`, `tools/verify/report.py`); the source decides. Two exceptions sit outside the report: in `file` mode
`scripts/verify_motion.sh` exits non-zero when the Blender run itself fails (in `build` mode it carries on), and on a BVH
Blender's reading feeds `B4-reader`, which is judged. It reads each file the pipeline wrote in Blender (`tools/verify/blender_read.py`, `fbx` service, run by
`scripts/verify_motion.sh`) and compares Blender's evaluated vertices with the SDK's, index to index (the importer keeps
the control-point order), after one fitted similarity per file, within `blender_tol` of extent (`independent` evidence).
The fit is judged too, so it can absorb units and axes but not a real resize or move: its scale must match the file's
unit factor (`UnitScaleFactor`/100, 0.01 for cm) and its shift must stay within `blender_tol` of extent; the note gives the
fitted scale, the expected one and the shift. A mesh Blender drops or an import that fails is `FAIL`; a skin Blender loses
is caught only through the vertex gap (nothing checks for it directly). No Blender output is `NOT RUN`; like every C6
line it stays out of the verdict. `blender_tol` is ten times the worst gap measured on the pipeline's files (1e-5, eight rigs). The
vendor file is read too but only noted, never judged: the readers differ on it by 7e-4 to 5.8e-3 (Blender's importer).
`tests/test_verify.py` never starts Blender, so its mutation rows ignore a `C6` `NOT RUN`; the comparison itself is
tested on a stand-in (`test_judge_refuses_what_it_cannot_read`): an npz in `blender_read.py`'s format written from the SDK's own
deformed vertices times the file's unit factor must give a numeric `PASS` on every file, and the same npz scaled 2.5 must `FAIL`.
That tests the comparison and the judged fit, not Blender's reading.

**C4-symmetry** (`derived`) is declared per rig and per layer in `configs/verify/limits.yaml` (owner-set, empty of rigs until
the owner sets them; its header shows the shape): `skeleton: {position, rotation_deg}` and/or `mesh`. A layer that is not declared gives
no line, so it never blocks the verdict; a rig may declare either layer, both or neither. The zero file is mirrored across the
character's middle plane, the root's YZ plane (x = the first skeleton joint's x, in PoseYdon's frame). `C4-symmetry-skeleton` pairs left and
right joints by name (the tokens in `symmetry_sides`, `configs/verify/verify.yaml`) and compares the mirrored position as a fraction of the
joints' extent (the line's value) and the mirrored world rotation in degrees (in `where`), each within its limit. `C4-symmetry-mesh` measures
the distance from every mirrored vertex of the modelled skins to the nearest vertex (`scipy.spatial.cKDTree`), as a fraction of mesh extent.
Blind spots: a joint whose name matches no token has no partner and is not judged, and the rotation comparison
is blind to a half turn about a local bone axis (`_symmetry`, `tools/verify/checks.py`). The measured values per rig are in the owner's hands
(the table is kept outside the repo and not published). `tests/test_verify.py` declares a Goat limit in a temporary config: a clean
run passes both lines, a hind leg turned 10 degrees fails the skeleton line, an undeclared rig has no line.

Known disagreement, Crow (`ascend`): C6 FAILs on `2_prepared`, `3_model` and `4_roundtrip` (4.9e-3 of extent; fitted
scale 0.0039 against 0.01) while `5_zero` agrees at 3e-8. The fault is Blender's reading, not the pipeline's: the SDK's
joints on the vendor FBX match the vendor's own `__Ascend.bvh` to 2.2e-6 of extent, Blender's gap on the vendor file is the
same (5.8e-3), and Blender keeps the mesh rigid, so it poses the joints differently. Crow has a `Null` node scaled 5
with `eInheritRrSs` on every node; the exact cause is not pinned. C6 being a side check, it needs no allowance.

**BVH files** (`tools/verify/bvh.py`; `file FILE.bvh`, a BVH being a normal input, mesh or no mesh). A BVH carries no mesh, so
the mesh checks (`C1`, `C2a`, `C6`, `C7-sheets`, `B3-mesh`) do not apply: they are left out of the report and named under
`run.not_applicable` ("no mesh in this input"; `B3-mesh` reads "needs a pipeline BVH in the asset's frames"), never `NOT RUN`, and the verdict rests on the joints. `C5` reads FBX files only,
so it is listed there too. The source is the BVH given with `--reference`, or, with `--rig` and `--data`, the rig's FBX clip of the
same action name (`__DownLoop.bvh` against `Camel-DownLoop.fbx`; else the rig's reference skin). `B1-layout` compares the HIERARCHY text
(joints, nesting, channels, End Sites; numbers left out) and the frame rate with a BVH source, and is not applicable with an FBX source:
there is no user BVH to match, so it is named in `run.not_applicable` and the joints decide. `B2-joints` compares world positions per frame: with a BVH
source directly, with an FBX source after one fitted similarity (units, axes; the vendor BVH differs from its FBX in per-joint frames,
so rotations are not compared) and only when the FBX has as many frames as the file, else `NOT RUN` (a bone length is no stand-in:
vendor rigs animate position channels). Both are within `bvh_tol` of extent (`independent`, `derived` for a repaired reference),
10x the worst measured (vendor Camel against its FBX, 1e-5). `B3-mesh` runs only when a `Case` names a rig with an FBX skin (no
`file` run today): the file's joints drive the reference skin through `FBX.from_animation` and C5's mesh limits judge it
(`driven` evidence); joints with no rotation channels stay at the asset's rest, and a vendor BVH (per-joint frames differ) gives a
false red, only BVHs in the asset's frames (the pipeline's) are meant. `B4-reader` is Blender's BVH importer
(`tools/verify/blender_read.py`, run by `scripts/verify_motion.sh file ...`) against our reader, joint positions after one similarity
within `blender_tol`, the fitted scale held to 1; it agrees with the SDK-side reader on vendor BVHs to 1.1e-5 at worst (39 files, 8 rigs),
unlike its FBX import (see C6). No loss law is applied to a BVH: `B2-joints` wants the file equal to its source, so the
round trip's own `4_roundtrip.bvh` against the source clip is red by the traced losses alone (Goat `attack`, measured before
`enforce_rigid` recorded its per-clip translation: 0.52 of extent at the held `Null`, 0.04 to 0.08 on the limbs from
`enforce_rigid`), and the round trip is judged through its FBX.
`tests/test_verify.py` (`test_bvh_files_with_and_without_a_mesh`) runs the lines directly on a vendor
Camel BVH (offset, channel order, NaN, truncation, empty) and `file` on a meshless one; B4 needs Blender, so it is `NOT RUN` there.

**Sheets** (`tools/verify/sheet.py`, into `<run>/sheets/`, named in `<run>/report.json` under `run.sheets`): the reference mesh
above and the file's below, in front, side, top and 3/4 views, at the first sampled frame (standing in for the rest
pose) and at the frame of worst error. Four kinds: C2a draws each stage's own skin against the reference under the
file's joints (`<stage>_*`: skin faults only); C2b draws `4_roundtrip` (the `floor` file on a floor run) against the expected pose, no fit; C3 draws
`2_prepared` and `3_model` against the expected pose put in place by the *recorded* placement; C4 draws `5_zero`
against the rig at rest, likewise (`<stage>-vs-expected_*`, `5_zero-vs-rest_*`). So a file written in the wrong place
looks it. The camera is fixed from the reference's bounds, never the file's. Vertices are coloured by their distance
from the reference as a fraction of extent on one fixed log scale (1e-6 blue to 1e-1 red, clipped beyond), printed on
the sheet. Same files give the same bytes. They are for reading and never change a verdict, except that a run which
should have written some and wrote none gets `C7-sheets: NOT RUN`; a rig with no mesh is listed under
`run.not_applicable`. `judge(run, sheets=False)` skips them (the mutation rows do).
`scripts/verify_motion.sh --smoke` carries on past a rig that fails to build.

The pipeline's own code cannot serve as the reference, because that would be circular:

- The **loss laws** (`tools/verify/laws.py`) restate what each lossy stage is defined to
  do, written from each stage's stated definition and never imported from
  `poseydon.build` or `poseydon.features`. `tests/test_verify.py` guards that rule.
  A joint's rotation there is its world matrix with unit columns (under `local_scale`, a GLB's,
  its whole linear part). Under an unevenly scaled parent that frame is sheared, so the laws
  undo it with its inverse, not its transpose.
- The **reference skin** (`tools/verify/skin.py`) deforms the vendor mesh by plain linear
  blend skinning, independently of the SDK's own evaluation.
- **Blender** is a second, independent reader of the written files
  (`tools/verify/blender_read.py`).

Most tolerances in `configs/verify/verify.yaml` carry a comment giving the date, the run
and the measured floor they were set from; `inventory_tol`, `stretch_margin`, `joint_unused_deg` and
`joint_floor_deg` do not.
Each check records what it rests on (its `Evidence`). The `Evidence` docstring says
pipeline evidence is never proof on its own, but the verdict does not read it: a
`PIPELINE` line that passes counts as a pass (`tools/verify/report.py`).

`tests/test_verify.py` turns the verifier on itself. It mutates a built round trip and
expects the verifier to go red on the check that owns each mutation.
