# The round trip

Code: `src/poseydon/build`, `src/poseydon/features/reduce.py`, `src/poseydon/export/rig.py`, `src/poseydon/io`

<div class="parallax-overview" data-label="Overview" markdown>
The round trip is the path of an animation from the user's file to the model. Then it goes back into
the same file.

PoseYdon works on characters of any shape. Each vendor builds its characters in its own way:
other axes, another scale, other joints. The model cannot learn from that mix. So PoseYdon first
changes each animation to one standard form.

But the user wants the result on their own character, not on the standard form. So the way back
must undo each change exactly. This need shapes all of the preparation: each step records what it
changed.

The [User Guide's first page](index.md) showed the whole system. This page answers the first
question of a user. How does my character become training data? How does new motion come
back onto it?

<div class="parallax-short" markdown>
Preparation changes each clip to one standard form, and records each change. The reduction hides
the joints that carry no motion. The way back undoes each step, last step first, with the
recorded values.
</div>
</div>

<div class="parallax-story" data-label="Step by step" markdown>
<div class="parallax-figure" markdown>

```parallax
kind: flow
title: The way out, then the way back
steps:
  - id: source
    label: The user's file
    text: The character as the vendor made it, with its own axes, scale and joints.
    code: src/poseydon/io
  - id: prepare
    label: Prepare
    text: A chain of stages changes each clip to the standard form, and records each change.
    code: src/poseydon/build/prepare.py
  - id: reduce
    label: Reduce
    text: The model view hides the joints that carry no motion.
    code: src/poseydon/features/reduce.py
  - id: model
    label: The model
    text: The model makes new motion in the model view.
  - id: expand
    label: Expand
    text: Each hidden joint comes back.
    code: src/poseydon/export/rig.py
  - id: restore
    label: Restore
    text: Each stage is undone, last stage first, with its recorded values.
    code: src/poseydon/export/rig.py
  - id: write
    label: Write
    text: The clip goes into a copy of the user's own file.
    code: src/poseydon/io
  - id: test
    label: Check
    text: The round-trip test compares the result with the source.
    code: tests/test_roundtrip.py
```

</div>
<div class="parallax-steps" markdown>

## 1) The user's file {#source}

The trip starts with the user's file. The file holds a character: a skeleton of joints, a mesh
that the joints move, and its animations. PoseYdon calls one animation a clip. It reads FBX, GLB
and BVH files.

In the file, all is as the vendor made it: its axes, its scale, its joints. This page calls that
state the **source**. For example, a file can have +Z up, so the character lies on its side.

The result goes back in the format of the user's file. A GLB character gets a GLB, and an FBX
character gets an FBX. Nothing converts between the two, so PoseYdon refuses the other format.

## 2) Preparation {#prepare}

Preparation changes each clip to the standard form, one step at a time. PoseYdon calls each step a
stage. The `prepare:` list of the dataset's config gives the stages, in order. Each dataset has
its own chain:

```parallax
kind: tabs
title: Two chains from the dataset configs
tabs:
  - label: Truebones
    lang: yaml
    text: |
      # configs/data/truebones.yaml
      prepare:
        - {type: up_axis}
        - {type: rest_relative}
        - {type: promote_root}
        - {type: enforce_rigid, joint_translation: drop}
        - {type: face_rest_axis, axis: "+Z"}
        - {type: face_axis, axis: "+Z"}
        - {type: centre_xz}
        - {type: scale, target: 0.20921428571428569}
        - {type: ground, mode: mesh}
  - label: Objaverse and UniMate
    lang: yaml
    text: |
      # configs/data/objaverse.yaml, configs/data/unimate.yaml
      prepare:
        - {type: up_axis}
        - {type: prune_unskinned}
        - {type: bfs_order}
        - {type: enforce_rigid, joint_translation: drop}
        - {type: face_axis, axis: "+Z", on_degenerate: nearest}
        - {type: centre_xz_clip}
        - {type: scale, mode: diameter, target: 2.0}
        - {type: ground_clip}
```

The stages do these changes:

- `up_axis` turns the whole character so that its up axis becomes +Y. The rig's manifest (a
  small file beside the character) gives its old up axis.
- `rest_relative` changes how the rotations are written. After it, zero rotation on all joints
  gives the pose without animation (the rest pose).
- `promote_root` acts on files that put the top joint on the floor, below the body. It moves the
  top joint up to the first joint of the body.
- `prune_unskinned` removes each joint that moves no part of the mesh and does not move in any
  clip.
- `bfs_order` gives the joints new numbers, level by level from the top joint.
- `enforce_rigid` gives each bone one fixed length.
- `face_rest_axis` turns the whole character so that its rest pose faces +Z.
- `face_axis` turns each clip so that its first frame faces +Z.
- `centre_xz` moves the character so that its top joint is above the origin on the rest pose.
  The clip version, `centre_xz_clip`, does the same for each clip, on its first frame.
- `scale` scales the character. Truebones sets the mean bone length to 0.2092, the reference
  skeleton's. Objaverse sets the longest path along the bones to 2.0.
- `ground` moves the character so that its rest pose stands on y = 0. With `mode: mesh`, the
  lowest point of its mesh sets the floor. The clip version, `ground_clip`, puts each clip's lowest joint on y = 0.

### Each stage records what it changed

The way back cannot measure the clip again: the change removes what it would measure. For example,
`face_axis` turns the clip to face +Z. After that, the clip no longer shows which way it faced
before.

So each stage in `src/poseydon/build/prepare.py` has an `invert` beside its `apply`. The values
that it measured go to `<paths.rigs>/<Rig>/preproc.npz`, together with the chain itself. So the way
back undoes a corpus with the chain that built it, not with today's config. A stage that
measures nothing is recorded too, with no values. So `export` can tell it from a stage that the
corpus never had.

### Once per character, or for each clip

A stage measures either once per character (rig scope) or once per clip (clip scope). A rig stage
measures on the rest pose, and every clip of the character uses the result. The choice changes the
result. Two examples:

- **The floor.** Measured once, the floor is the same for all clips. A flying creature stays in
  the air, and a crouch stays lower than a stand. Measured clip by clip, each clip goes down to the
  floor. The creature lands, and the crouch rises. So the module's docstring gives most stages rig
  scope.
- **The facing.** Each clip can start in a different direction. In the Truebones chain,
  `face_axis` is the only clip stage. It turns each clip's top joint, so that the clip's own first
  frame faces +Z.

A rig stage can also record something for each clip (`clip_keys`, written by its `record`). That
is what its `apply` takes out of that clip, and what only that clip can give back.
The stage `prune_unskinned` records the rotation of each joint that it removes. The stage `enforce_rigid` records each
joint's translation beyond its fixed length (`dropped`). So the prepared clip, and the model, see
rigid bones at the rest pose's lengths.

### Add your own stage

Each stage is a small class with three parts. The part `fit` measures, and `apply` changes the clip. Then
`invert` undoes the change with the same values. The chain stores what `fit` measured.

A stage also names the stages that must come before it (`after`). The chain refuses a wrong order
when it is built. So PoseYdon can undo any chain that a config lists, last stage first.

This helps research: you can change the standard form and train again, and export still works.
It helps applications more: an application gets each result back on its own character, for any
chain.

```python
from poseydon.build.prepare import PrepareStage, RIG

class MyStage(PrepareStage):
    name = "my_stage"        # the config's type:
    scope = RIG              # measure once per character
    after = ("up_axis",)     # stages that must come first

    def fit(self, anim, resolved):   # measure
        ...
    def apply(self, anim, params):   # change
        ...
    def invert(self, anim, params):  # undo, with the same values
        ...
```

A new stage registers itself by its `name`. The config names its module in `custom_imports`, and
its `type:` in `prepare:`.

### Preparation on disk

`poseydon prepare --data <dataset> [--rigs ...]` runs the build from `configs/build.yaml`. The
build has two stages on disk, and each file has one writer:

- **Stage 1** (`prepare_clips` in `src/poseydon/build/run.py`) reads the raw clips through the
  dataset's `source:`. It runs the `prepare:` chain. It writes the prepared BVH files and
  `preproc.npz`. A rig or clip that fails gets a line in the closing warnings, and the run goes
  on. A failed rig keeps what an earlier run wrote for it.
- **Stage 2** (passes in `src/poseydon/build/pipeline.py`) writes `skeleton.npz`, `stats.npz`,
  each clip's `.npz` and the index. Section 3 tells what it does.

`prepare` in `src/poseydon/build/run.py` is the same call from Python. The command exits non-zero
when stage 2 fails a rig or writes no clip. In a checkout, `scripts/process_dataset_truebones.py`
runs stage 1 alone. With `--check-against`, it writes UniMate's replication report.
`scripts/build_features.py` runs stage 2 alone, with `--stats-only` and `--relabel`.

### A clip added later

`RigRecord.prepare` takes a new clip of a rig to the prepared space, after the corpus was built.
Stage 1 alone would measure the rig again on that clip. Then the result would depend on the clips
that came with it. Rig cleanup decides from every clip of the rig. An `fbx_cache` source takes its
rest pose from one of the clips.

So `RigRecord.prepare` uses what the corpus recorded:

- It keeps the joints that cleanup kept.
- It applies the rig's scale.
- It puts the rig's source rest offsets (`RigTransform.rest`, in `preproc.npz`) in place of the
  clip's own bind.

Only the clip stages measure the new clip. A `preproc.npz` from before this record must be
prepared again.

## 3) What the model sees {#reduce}

The model does not need every joint. Some joints carry no motion. For example: a tip with no length that never
turns, or a part that stays still in all clips. The reduction (`src/poseydon/features/reduce.py`,
the config's `reduce:` list) hides these joints from the model.

The reduction does not delete them from the prepared files. Stage 2 applies it each time it makes
the model's features, and records it in `skeleton.npz`. On the way back, each hidden joint returns.
This page calls what the model sees the **model view**.

The Truebones config lists three rules. The reduction tries them in this order, joint by joint:

- `drop_still` hides a joint that turns less than 0.5° in all clips, together with the joints
  below it. On the way back it returns at its fixed rotation.
- `drop_end_sites` hides each tip joint with no length and no rotation of its own. BVH files have
  such tips (End Sites) at each end of the skeleton. Under `rot6d_joint`, a tip with no length goes
  only if it never turns. A tip of a mesh source can turn the skin.
- `fold_into_root` hides a joint with no length that is the only joint below the top joint. The
  46 Biped characters of Truebones carry `Hips` above `Bip01_Pelvis`, at the same point.

The Objaverse and UniMate configs hide no joint (`reduce: []`).

The reduction's docstring gives the reason for the fold. A fold into a parent loses the world
rotation of that parent. The top joint is the one parent whose rotation moves no skin. The fold
also gives every skeleton the same top joint, with one joint. The owner's reason is quoted there.

So joints leave at two points, and the difference matters:

| | Rig cleanup | Reduction |
|---|---|---|
| Where | stage 1 (`src/poseydon/build/cleanup.py`, for example `prune_unskinned`) | stage 2, when the features are made |
| Needs | every clip of the rig, and its skin weights | the prepared clips |
| On disk | the joint is gone from the prepared files | the prepared files keep the joint |
| Used by | `configs/data/unimate.yaml`, `configs/data/objaverse.yaml` | `configs/data/truebones.yaml` |

A clip lives in one of three spaces (`src/poseydon/export/rig.py`):

| Space | Joints | Frame |
|---|---|---|
| model view | reduced | canonical |
| prepared | every joint left after cleanup | canonical |
| source | the user's rig as supplied | the user's |

The pipeline's docstring says that only `stats.npz` depends on the feature schema. In the code,
`skeleton.npz` does too. The reduction follows the schema's rotation layout (`rot6d_joint` or
`rot6d_bone`). So a change of block list runs the stats pass again. A change of rotation layout
needs the skeleton pass too.

## 4) Expand {#expand}

The model makes a new clip in the model view. Three steps take it back into the user's file. Each
step undoes a part of the way out.

`RigRecord.expand` goes from the model view to the prepared space. It puts back each joint that
the reduction hid. The clip now has all the joints of the prepared character.

## 5) Restore {#restore}

`RigRecord.restore` goes from the prepared space to the source. It undoes each stage, the last
stage first, with the values that each stage recorded. The clip is now in the user's axes and
scale.

`facing_from=<action>` restores with that clip's own recorded values:

- its own facing;
- the joint translation that `enforce_rigid` dropped, on a clip of its length;
- the motion of the joints that `prune_unskinned` removed, on a clip of its length.

Without it, the clip gets the rig's facing, the rest pose's. Its bones stay rigid. The removed
joints stay at their bind pose. A generated clip has no record, so it always comes back this way.
So does a clip of another length than its record.

A removed joint with no kept joint below it turns as it did in that clip. Every other removed
joint comes back at its bind pose.

## 6) Write {#write}

The writer puts the clip into a copy of the user's own character file. The mesh and the materials
stay as they are. Only the animation changes.

`poseydon export --format glb` writes onto `rest.glb`, and `--format fbx` onto `rest.fbx`. PoseYdon
refuses the other format for a rig, because nothing converts between the two. It also refuses a
folder that holds both `rest.fbx` and `rest.glb`, and does not guess.

### FBX through the Autodesk SDK, not Blender

`src/poseydon/io/fbx.py` reads and writes FBX with the Autodesk FBX SDK. Its docstring gives the
reason. Blender's exporter changes rotations to float32 XYZ Euler angles. Its "compatible Euler"
step writes a different rotation near gimbal lock (two rotation axes in line). On the Flamingo
character, the top joint came out 4.76° wrong.

The SDK is licensed, x86-64 only, and each user fetches it.
In a checkout, run `scripts/fetch_third_party.sh --accept-fbx-license`, then `uv sync --group fbx`.
Outside a checkout, `pip install` the SDK wheel.

Without the SDK, `poseydon export --format fbx` exits 2. It prints one line that names both routes
(`_export` in `src/poseydon/cli.py`). The package `poseydon.io` leaves `fbx` out of `__all__`, so
`from poseydon.io import *` still works. Blender stays only for rendering (`scripts/render_fbx.py`)
and as the verifier's second reader.

### GLB back onto the rig's own file

A GLB rig (`configs/data/objaverse.yaml`) gets its result back as a GLB. `GLB.from_animation` in
`src/poseydon/io/gltf.py` writes it, with no FBX SDK. It works as the FBX export does. The rig's
rest asset is its own file, `rest.glb`, with only the rest clip's animation
(`tools/build_rest_fbx.py`).

The writer replaces that animation with one that has a key on every frame. Each joint drives the
node of its name. Mesh, skin, materials and textures keep the file's bytes.

Each driven node keeps the local scale that the asset has on its first frame. The file's own clips
do the same. FBX export does not: it holds the world scale. The reason is shear:

- Some Objaverse rigs scale a parent a little differently on each axis. For one rig, the
  difference is a factor of 20.
- Under such a parent, a turning child's world matrix holds a shear.
- No node of translation, rotation and scale can hold a shear. So a held world scale would push
  the error into the rotation.

So the writer solves each local rotation with Newton steps. The result gives the clip's world
rotation exactly, under the asset's local scale. The world scale then comes out as the source's.

A mirrored node has a negative determinant. Its x axis is taken off before its rotation is read
(`unmirrored` in `src/poseydon/core/rotations.py`). The clip cache and the writer do the same.
`rotation_part` alone would flip the node's smallest scale direction. With scales that are almost
equal, rounding noise picks that direction frame by frame. Those frames came back 180° wrong about
one axis. This happened on 15 Objaverse clips of 5 rigs, in BVH and GLB.

The writer stores a driven node as translation, rotation and scale. glTF cannot animate a node
stored as a matrix. 2,068 of the 7,373 Objaverse files have such nodes. The writer drops
morph-target (blend-shape) motion, because a clip has none.

### BVH

A BVH writes a tip joint with no channels. So `poseydon export` to BVH, with no user BVH layout to
follow, writes each tip as a joint with rotation channels. It adds position channels where the
tip moves, and a zero-length End Site below it (`leaf_rotations` in `src/poseydon/io/bvh.py`).
Our reader drops that End Site again.

The writer stores each number as the shortest text that reads back to the same float64
(`_number`). Any fixed rounding is too coarse for some rig. For example, take a rig two
centimetres tall, whose top joint walks one metre away. With six decimals, it comes back 2e-5 of
its size wrong.

## 7) The check {#test}

Some parts do not come back exactly. This is by design. The round-trip test,
`tests/test_roundtrip.py`, does not check these parts:

- the locator chain above a top joint that `promote_root` moved;
- the rotation of the top joint, where the reduction folded a joint into it;
- the motion of the joints that `prune_unskinned` removed above a kept joint;
- in the export part of the test, the world rotation of each joint that the reduction hid
  (`drop_end_sites` and `drop_still`).

A removed joint with no kept joint below it comes back with its recorded rotation, at its rigid
length. The reduction part of the test holds a still joint only within the dataset's `drop_still`
degrees, not exactly. That is `0.5` in `configs/data/truebones.yaml`.

The test checks all other parts:

- the skeleton;
- the path of the top joint;
- every other world rotation that a file can show;
- the position of every other joint, with its own translation.

An FBX or GLB file gives every node a rotation, so a tip's rotation shows there. A BVH tip shows a
rotation only through the channels that the writer adds.

`test_round_trip` also prepares each raw clip again with `RigRecord.prepare`. It uses a bind 1.5
times the rig's. It compares the result with the corpus clip, in the top joint's frame.

Each synthetic corpus has a joint that moves on purpose. So `test_round_trip` checks a clip's own
joint translation through the files:

- The `synthetic` Biped's `Head` stretches along its bone, through its position channels.
- The `synthetic_glb` take `Reach` gives every skinned tip (hands and feet) a translation track.

`test_up_axis` makes every kept joint below the top joint of one clip move, before preparation. It
checks that the inverted clip, and the BVH written from it, put them back.

### The check for GLB

The verifier does not read GLB yet. So for a GLB rig, the round-trip test is the evidence
(`test_round_trip_mesh`). That test reads the written file back with `GLB.read`. The same reader
made the source cache that it compares against. So a misread glTF rule would cancel out. An import
of both files in Blender is the independent check.

On a GLB rig, the test also gives the verifier's loss laws a clip held at the rig's rest pose. The
laws run in their local-scale mode (`SourcePose.local_scale`). They must leave the clip in place.
This holds also where a node scaled unevenly shears the rest frames below it (`synthetic_glb`'s
Mirror).

Then the test gives the laws the moving source clip. Every joint of the written file must sit
where the laws put it, removed joints too. Position and frame must agree within `FBX_TOL`. The laws
read the rig's rest pose: its rest clip's bind, as the source does. On Objaverse, another clip's
bind can differ. The laws hold nodes outside the skeleton at the asset, as the writer does.

The test compares a mirrored node's rotation in the same way. It takes the x axis off both sides,
frame by frame (`unmirrored`), so it compares well-defined rotations. Frame by frame matters: a
clip can animate a node's scale through zero. That mirrors the node on frames where the asset is
not mirrored. This happens in 2 Objaverse clips. The writer keeps the asset's mirror, so those
frames come back unmirrored. This is the same loss of scale as below.

The test checks scale by format, for the same reason as the writer. An FBX node's world scale must
be the asset's. A GLB node's world scale must be the source's. That holds where the source keeps the asset's
local scale on the node and above it. A clip that animates scale, or moves a node above the
skeleton, loses that by design. Bear's `feast` does in FBX.

</div>
</div>

<div class="parallax-end" data-label="Summary" markdown>
The round trip lets one model learn from characters of any shape. It gives each result back on the
user's own character.

1. [Preparation](#prepare) changes each clip to one standard form. Each stage records what it
   changed.
2. [The reduction](#reduce) hides the joints that carry no motion. It deletes nothing from the
   files.
3. [The way back](#restore) undoes each step, last step first, with the values that the way out
   recorded.
4. [A few parts](#test) do not come back exactly, by design. The round-trip test checks all the
   others.

So you can change the chain, or add your own stage, and the way back still works.

**Where next:** the model works in the model view. [Motion representation](representation.md)
tells what one frame of it holds.
</div>
