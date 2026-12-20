# The round trip

Code: `src/poseydon/build`, `src/poseydon/features/reduce.py`, `src/poseydon/export/rig.py`, `src/poseydon/io`

A user hands over a rig, the model generates on a canonical one, and the result has to
come back on the user's rig. Everything in preparation is shaped by that last step.

## Every preparation stage is invertible, and its fit is stored

Each stage in `src/poseydon/build/prepare.py` declares an `invert` beside its `apply`.
The parameters it fitted go to `<paths.rigs>/<Rig>/preproc.npz` together with the chain itself,
so a corpus is inverted by the chain it was built with rather than by today's config.
The module docstring gives the reason: some fits cannot be recomputed. The facing
rotation comes from a clip's own frame 0, and once the file already faces +Z it is gone.
A stage that fits nothing is recorded too, with no parameters, so
`export` tells it from a stage the corpus was never prepared with.

A stage that must follow another says so in `after`, and a chain in the wrong order is
refused when it is built.

## Rig scope and clip scope

A stage fits either once per **rig**, against the rest pose, with every clip reusing the
result, or once per **clip**. The docstring's reason for fitting most stages per rig is
that fitting per clip would ground a flying creature onto the floor and erase the height
difference between a crouch and a stand. In the Truebones chain
(`configs/data/truebones.yaml`), `face_axis` is the only per-clip stage: each clip's root
is turned so its own frame 0 faces +Z.

A rig-scoped stage can also record something per clip (`clip_keys`, written by its
`record`): what its `apply` takes out of that clip and only that clip can give back.
`prune_unskinned` does, with the rotation of each joint it removes, and so does
`enforce_rigid`, with each joint's translation beyond its offset (`dropped`). The prepared
clip, and so the model, sees rigid bones at the rest pose's offsets; restoring a clip with
its own record (`facing_from=<action>`) gives back its joint translation, while a clip with
no record (generated motion), or of another length than the record, stays rigid.

## Two stages on disk, each file with one writer

- **Stage 1** (`prepare_clips` in `src/poseydon/build/run.py`) reads raw clips through the
  dataset's `source:`, runs the `prepare:` chain and writes the prepared BVH and
  `preproc.npz`. A rig or clip that raises is named in the closing warnings and the
  run goes on (a broken rig keeps whatever an earlier run wrote for it).
- **Stage 2** (passes in `src/poseydon/build/pipeline.py`)
  writes `skeleton.npz`, `stats.npz`, each clip's `.npz` and the index.

`poseydon prepare --data <dataset> [--rigs ...]` runs both, from `configs/build.yaml`
(`prepare` in `src/poseydon/build/run.py` is the same call from Python), and exits non-zero
when stage 2 fails a rig or writes no clip. In a checkout, `scripts/process_dataset_truebones.py`
runs stage 1 alone (with `--check-against`, UniMate's replication report) and
`scripts/build_features.py` stage 2 alone (with `--stats-only` and `--relabel`).

The pipeline's docstring says only `stats.npz` depends on the feature schema. In the
code, `skeleton.npz` does too: the reduction is built for the schema's rotation layout
(`rot6d_joint` or `rot6d_bone`). So a change of block list re-runs the stats pass, but a
change of rotation layout needs the skeleton pass as well.

## Three spaces, and two kinds of joint removal

A clip lives in one of three spaces (`src/poseydon/export/rig.py`):

| Space | Joints | Frame |
|---|---|---|
| model view | reduced | canonical |
| prepared | every joint left after cleanup | canonical |
| source | the user's rig as supplied | the user's |

`RigRecord.expand` goes from the model view to prepared, and `RigRecord.restore` goes
from prepared to source. `RigRecord.prepare` goes the other way, from source to prepared,
for a clip added after the corpus was built. Run alone, stage 1 would refit the rig on
that clip, and the result would depend on which clips came with it: rig cleanup decides
from every clip of the rig, and an `fbx_cache` source takes its rest pose from one of them.
`prepare` instead reuses what the corpus recorded. It keeps the joints the cleanup kept,
applies the rig's scale, and puts the rig's source rest offsets (`RigTransform.rest`, in
`preproc.npz`) in place of the clip's own bind. Only the per-clip stages fit on the new
clip. A `preproc.npz` written before this record existed must be prepared again.

Joints leave at two different points, and the difference matters:

- **Rig cleanup** (`src/poseydon/build/cleanup.py`, for example `prune_unskinned`) runs in
  stage 1. It needs every clip of the rig plus its skin weights, and what it removes is
  gone from the prepared files. Stage 1 records each removed joint's rotation per clip
  in `preproc.npz`; on the way back a removed joint with no kept joint below it turns as
  it did in that clip, and every other removed joint, or any joint of a clip with no
  record (generated motion), is restored at its bind pose. `configs/data/unimate.yaml` and
  `configs/data/objaverse.yaml` use it.
- **Reduction** (`src/poseydon/features/reduce.py`, the `reduce:` list) is a lens applied
  at feature time and never baked into the corpus. It drops zero-length leaves, still subtrees
  and a zero-length sole child of the root, and it puts each of them back on export. Under
  `rot6d_joint` a zero-length leaf drops only if it never turns: a BVH End Site has no
  rotation, but a mesh source's leaf node may turn skin.

The reduction docstring explains the root fold. Folding into a parent loses that
parent's world rotation, and the root is the one parent whose rotation drives no skin.
The fold also gives every skeleton the same one-joint root (the 46 Biped rigs carry
`Hips` above a coincident `Bip01_Pelvis`). The owner's rationale is quoted there.

## What the trip loses by design

`tests/test_roundtrip.py` lists what it deliberately does not assert:

- the locator chain above a promoted root;
- the root's own rotation where a joint was folded into it;
- the motion of the joints `prune_unskinned` removed above a kept joint (one with no
  kept joint below it comes back with its recorded rotation, at its rigid offset);
- in the export leg, the world rotation of every joint the reduction drops (End Sites and
  still subtrees, `drop_end_sites` and `drop_still`): the leg leaves each DROP joint out of its rotation
  check. The reduction leg holds a still joint only to the dataset's `drop_still` degrees
  (`0.5` in `configs/data/truebones.yaml`), not exactly.

Everything else is asserted: the structure, the root trajectory, every other observable world
rotation, and every other joint's position, its own translation included. A leaf's rotation is observable when the source is an FBX or
GLB, which gives every node one. A BVH writes a leaf with no channels, so `poseydon export`
to BVH with no user BVH layout to follow writes each leaf as a joint with rotation channels
(and position channels where it translates)
and a zero-offset End Site below it (`leaf_rotations` in `src/poseydon/io/bvh.py`); our
reader drops that End Site again. The writer stores every number as the shortest text that
reads back to the same float64 (`_number`): any fixed rounding is coarse for some rig, and six
decimals put a rig two centimetres tall, whose root walks a metre away, 2e-5 of its size off.

`test_round_trip` also prepares each raw clip again with `RigRecord.prepare`, on a bind 1.5
times the rig's, and checks it against the corpus clip in the root's frame.

Each synthetic corpus has a joint that translates on purpose, so `test_round_trip` judges a
clip's own joint translation through the files: the `synthetic` Biped's `Head` stretches
along its bone through its position channels, and the `synthetic_glb` take `Reach` gives
every skinned leaf (hands and feet) a translation track. `test_up_axis` makes every kept joint
below the root of one clip translate before preparing it, and checks that the inverted clip,
and the BVH written from it, put them back.

## FBX through the Autodesk SDK, not Blender

`src/poseydon/io/fbx.py` reads and writes FBX with the Autodesk FBX SDK. Its docstring
gives the reason. Blender's exporter converts rotations to float32 XYZ Euler with a
"compatible Euler" step that, near gimbal lock, writes a different rotation (4.76° off on
Flamingo's root). The SDK is licensed, x86-64 only, and fetched by each user
(`scripts/fetch_third_party.sh --accept-fbx-license`, then `uv sync --group fbx`; outside a checkout, `pip install` of the SDK wheel). Without the SDK, `poseydon export --format fbx`
exits 2 with one line naming both routes (`_export` in `src/poseydon/cli.py`), and `poseydon.io`
leaves `fbx` out of `__all__`, so `from poseydon.io import *` still works. Blender stays only for rendering (`scripts/render_fbx.py`) and as the
verifier's second reader.

## GLB back onto the rig's own file

A GLB rig (`configs/data/objaverse.yaml`) gets its result back as a GLB, written without the FBX SDK
by `GLB.from_animation` in `src/poseydon/io/gltf.py`. It works as FBX export
does: the rig's rest asset is its own file, `rest.glb`, keeping only the rest clip's
animation (`tools/build_rest_fbx.py`). The writer replaces that animation with one keyed
on every frame, each joint driving the node of its name. Mesh, skin, materials and
textures stay the file's bytes. Each driven node keeps the local scale the asset has on its
first frame, as the file's own clips do, and FBX does not: FBX export holds world scale.
The reason is shear. Under a parent scaled unevenly (some Objaverse rigs differ by a few
parts in ten thousand between axes, one by a factor of 20), a turning child's world matrix
carries a shear that no translation-rotation-scale node can hold, so holding world scale
would push the error into the rotation. Instead each local rotation is solved, by Newton
steps, to give the clip's world rotation exactly under the asset's local scale, and the
world scale then comes out as the source's. A mirrored node (a negative determinant) has its x axis taken off before its rotation is read
(`unmirrored` in `src/poseydon/core/rotations.py`), in the clip cache and in the writer alike.
`rotation_part` alone would flip the node's smallest scale direction, and with near-equal
scales rounding noise picks that direction frame by frame: those frames came back 180
degrees off about one axis (15 Objaverse clips on 5 rigs, in BVH and GLB alike). A driven node is rewritten as translation,
rotation and scale, since glTF cannot animate a node stored as a matrix (2,068 of the
7,373 Objaverse files have such nodes). Morph-target (blend-shape) motion is dropped: a clip has none.

The test compares a mirrored node's orientation the same way, with the x axis taken off both
sides frame by frame (`unmirrored`), so it compares well-defined rotations. Frame by frame
matters because a clip can animate a node's scale through zero, mirroring it on frames where the
asset is not (2 Objaverse clips). The writer keeps the asset's mirror, so those frames come back
unmirrored, which is the same scale loss as below. The test's scale check differs by format for
the same reason as the writer: an FBX node's world scale
must be the asset's, a GLB node's the source's wherever the source keeps the asset's local
scale on it and above it. A clip that animates scale, or moves a node above the skeleton,
loses that by design, as Bear's `feast` does in FBX.

`poseydon export --format glb` writes onto `rest.glb` and `--format fbx` onto `rest.fbx`.
Asking a rig for the other format is refused, because nothing converts between the two.
A folder holding both `rest.fbx` and `rest.glb` is refused rather than guessed.
The verifier does not read GLB yet, so a GLB rig's evidence is the round-trip test
(`test_round_trip_mesh`). That test reads the written file back with `GLB.read`, the
same reader that made the source cache it compares against, so a misread glTF convention
would cancel out; importing both files in Blender is the independent check.
On a GLB rig the same test also feeds the verifier's loss laws, in their local-scale mode
(`SourcePose.local_scale`), a clip held at the rig's rest pose, and they must leave it in place,
including where an unevenly scaled node shears the rest frames below it (`synthetic_glb`'s Mirror).
It then feeds them the moving source clip, and every joint of the written file, removed ones
included, must sit where the laws put it, position and frame within `FBX_TOL`.
The laws read the rig's rest pose: its rest clip's bind, as the source does (on Objaverse
another clip's bind can differ). Nodes outside the skeleton are held at the asset, as the
writer holds them.
