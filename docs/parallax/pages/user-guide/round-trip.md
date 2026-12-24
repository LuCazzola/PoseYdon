---
description: How does a vendor's file become one standard form, and how does new motion come back onto it?
hide:
  - toc
---

# The round trip

Code: `src/poseydon/build`, `src/poseydon/features/reduce.py`, `src/poseydon/export/rig.py`, `src/poseydon/io`

<div class="parallax-overview" data-label="Overview" markdown>

The round trip is the path of an animation from the user's file to the model. Then it goes back
into the same file.
{ .px-lead }

PoseYdon works on characters of any shape. Each vendor builds its characters in its own way:
other axes, another scale, other joints. The model cannot learn from that mix, so PoseYdon first
changes each animation to one standard form.

But the user wants the result on their own character, not on the standard form. So the way back
must undo each change exactly. This need shapes all of the preparation: each step records what it
changed. This chapter follows one clip from the first chapter's toolbox to the model and back.

<div class="parallax-short" markdown>

Preparation changes each clip to one standard form, and writes down each change. The reduction then
hides the joints that carry no motion. The way back undoes each step, last step first, so the result
returns on the user's own character.

</div>
</div>

<div class="px-wide px-light" markdown>

```parallax
kind: flow
layout: two-way
title: Blue is the way out, gold the way back. Each arrow back undoes the arrow above it. Select a box to go to its section.
forward: "Out: training and input"
back: "Back: the result"
turn: the model makes new motion
steps:
  - id: out-file
    label: User's file
    note: source
    link: "#source"
  - id: out-prepared
    label: Prepared
    note: corpus
    via: [prepare]
    link: "#prepare"
  - id: out-view
    label: Model view
    note: features
    via: [reduce]
    link: "#reduce"
  - id: back-view
    label: Model view
    note: new motion
    way: back
    link: "#back"
  - id: back-prepared
    label: Prepared
    note: space
    way: back
    via: [expand]
    link: "#back"
  - id: back-file
    label: User's file
    note: result
    way: back
    via: [restore, write]
    link: "#back"
```

</div>

<div class="parallax-story" data-label="Step by step" data-note="sections 1 to 5" markdown>
<div class="parallax-figure" markdown>
<div class="px-custom" data-script="javascripts/figures/rig.js" role="img" aria-label="A stick character that takes the pose of the step you read. In the source it lies on its side, because its file has +Z up. The preparation stands it up, faces it to +Z, scales it and puts it on the floor y = 0. The reduction shows its hidden joints dashed. On the way back the new motion walks, and goes back to the user's axes.">
<p>A stick character that takes the pose of the step you read: on its side in the source, upright and on the floor once prepared, back on its side in the user's file.</p>
</div>
</div>
<div class="parallax-steps" markdown>

## 1) The user's file {#source data-state="source" data-caption="Source: the character as the vendor made it. This file has +Z up."}

The trip starts with the user's file. The file holds a character: a skeleton of joints, a mesh
that the joints move, and its animations. PoseYdon calls one animation a clip. It reads FBX, GLB
and BVH files.

In the file, all is as the vendor made it: its axes, its scale, its joints. This page calls that
state the **source**. The file in the picture has +Z up, so the character lies on its side.

The result goes back in the same format: a GLB character gets a GLB, an FBX character gets an
FBX. Nothing converts between the two, so PoseYdon refuses the other format.

## 2) Preparation {#prepare data-state="source → prepared" data-caption="Each stage moves the character one step toward the standard form."}

Preparation changes each clip to the standard form, one step at a time. PoseYdon calls each step a
stage. The dataset's config file gives the list of stages, in order.

The way back cannot measure the clip again: the change removes what it would measure. For example,
`face_axis` turns the clip to face +Z. After that, the clip no longer shows which way it faced
before.

So each stage writes down what it changed, in a file beside the character (`preproc.npz`). The way
back reads this file, and undoes each change with the values in it. The file also holds the chain,
so the way back uses the chain that built the corpus.

Some stages measure once for the whole character, on its pose without animation. Others measure
each clip again. The choice changes the result. Two examples:

- **The floor.** Measured once, the floor is the same for all clips. A flying creature stays in
  the air, and a crouch stays lower than a stand. Measured clip by clip, each clip goes down to
  the floor, so the creature lands and the crouch rises.
- **The facing.** Each clip can start in a different direction. Measured clip by clip, each clip
  turns to face +Z on its first frame. Measured once, the clips keep their different directions.

```parallax
kind: flow
layout: cards
variants_label: Chain of
variants:
  - label: Truebones
    note: "Truebones: 9 stages. One of them measures each clip."
  - label: Objaverse
    note: "Objaverse: 8 stages, copied from the UniMate recipe. Three of them measure each clip."
forward: apply
back: invert
ends:
  - label: source
    note: the user's file
  - label: prepared
    note: the standard form
steps:
  - id: up-axis
    label: up_axis
    tag: once per character
    tone: lead-1
    text: Turns the whole character so that its up axis becomes +Y. A small file beside the character gives its old up axis.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: rest-relative
    label: rest_relative
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Changes how the rotations are written. After it, zero rotation on all joints gives the pose without animation. The character does not move.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: promote-root
    label: promote_root
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Some files put the top joint on the floor, below the body. This stage moves the top joint up to the first joint of the body, for example the hips. The small file beside the character names that joint. Without that name, the stage changes nothing.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: prune-unskinned
    label: prune_unskinned
    tag: once per character
    tone: lead-1
    only: [Objaverse]
    text: Removes each joint that moves no part of the mesh and does not move in any clip. It records the rotation and the position of each removed joint in each clip. The way back puts them back into the same clip.
    code: src/poseydon/build/cleanup.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: bfs-order
    label: bfs_order
    tag: once per character
    tone: lead-1
    only: [Objaverse]
    text: Gives the joints new numbers, level by level from the top joint. The character does not move.
    code: src/poseydon/build/cleanup.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: enforce-rigid
    label: enforce_rigid
    tag: once per character
    tone: lead-1
    text: Gives each bone one fixed length. It records how far each joint moved beyond that length, clip by clip. The way back puts that movement back into the same clip.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: face-rest-axis
    label: face_rest_axis
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Turns the whole character so that, without animation, it faces +Z.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: face-axis
    label: face_axis
    tag: each clip
    tone: lead-2
    only: [Truebones]
    text: Turns each clip so that its first frame faces +Z. It is the only clip stage in this chain.
    code: src/poseydon/build/prepare.py
    caption: Measured again for each clip.
    state: source → prepared
  - id: face-axis
    label: face_axis
    tag: each clip
    tone: lead-2
    only: [Objaverse]
    text: Turns each clip so that its first frame faces +Z. When that frame has no clear facing, the first frame that has one sets it.
    code: src/poseydon/build/prepare.py
    caption: Measured again for each clip.
    state: source → prepared
  - id: centre-xz
    label: centre_xz
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Moves the character so that its top joint, here the hips, is above the origin.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: centre-xz-clip
    label: centre_xz_clip
    tag: each clip
    tone: lead-2
    only: [Objaverse]
    text: Moves each clip so that its top joint is above the origin on its first frame.
    code: src/poseydon/build/prepare.py
    caption: Measured again for each clip.
    state: source → prepared
  - id: scale
    label: scale
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Scales the character so that its average bone length is 0.2092, the same as the reference skeleton.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: scale
    label: scale
    tag: once per character
    tone: lead-1
    only: [Objaverse]
    text: Scales the character so that its longest path along the bones, from one joint to another, is 2.0.
    code: src/poseydon/build/prepare.py
    caption: Measured once for the character, used by all its clips.
    state: source → prepared
  - id: ground
    label: ground
    tag: once per character
    tone: lead-1
    only: [Truebones]
    text: Moves the character up or down so that it stands on y = 0. The lowest point of its mesh sets the floor.
    code: src/poseydon/build/prepare.py
    caption: Prepared: +Y up, facing +Z, standard scale, on the floor.
    state: source → prepared
  - id: ground-clip
    label: ground_clip
    tag: each clip
    tone: lead-2
    only: [Objaverse]
    text: Moves each clip up or down so that its lowest joint, over all its frames, is at y = 0.
    code: src/poseydon/build/prepare.py
    caption: Prepared: +Y up, facing +Z, standard scale, on the floor.
    state: source → prepared
```

### Each stage can be undone, so you can add your own {#own-stage data-title="Your own stage" data-state="prepared" data-caption="Prepared: +Y up, facing +Z, standard scale, on the floor."}

Each stage is a small class with three parts. The part `fit` measures, `apply` changes the clip,
and `invert` undoes the change with the same values. The chain stores what `fit` measured.

So PoseYdon can undo any chain that a config lists, last stage first. A new stage needs `apply`
and `invert`, and `fit` only when it measures something. The config imports its module
(`custom_imports`) and lists it in `prepare:`. A stage names the stages that must come before it
(`after`), and the chain refuses a wrong order.

This helps research: you can change the standard form and train again, and export still works. It
helps applications more: an application built on PoseYdon gets each result back on its own
character, for any chain.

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

```yaml
# configs/data/my_dataset.yaml
custom_imports: [my_package.my_stage]
prepare:
  - {type: up_axis}
  - {type: my_stage}
```

```bash
poseydon prepare --data truebones --rigs Bear
```

## 3) What the model sees {#reduce data-state="model view" data-caption="Dashed: joints that the reduction hides. The model does not see them."}

The model does not need every joint. Some joints carry no motion. Examples are a tip with no length
that never turns, and a part that stays still in all clips. The reduction hides these joints from the model.

It does not delete them from the prepared files: it applies each time the model reads a clip. On
the way back, each hidden joint returns. This page calls what the model sees the **model view**.

The Truebones config lists three rules, tried in order for each joint. The Objaverse config hides
no joint (`reduce: []`).

```parallax
kind: flow
layout: cards
steps:
  - id: drop-still
    label: drop_still
    text: Hides a joint that turns less than 0.5° in all clips, with the joints below it. It comes back at its fixed rotation. It never hides the feet, or the joints that set the facing.
    code: src/poseydon/features/reduce.py
    caption: The reduction hides these joints. The model does not see them.
    state: model view
  - id: drop-end-sites
    label: drop_end_sites
    text: Hides each tip joint that has no length and never turns. BVH files have such tips at each end of the skeleton. A tip that turns stays, because it can move the skin.
    code: src/poseydon/features/reduce.py
    caption: The reduction hides these joints. The model does not see them.
    state: model view
  - id: fold-into-root
    label: fold_into_root
    text: Hides a joint with no length that is the only joint below the top joint. The 46 Biped characters of Truebones have one. The fold goes only into the top joint, whose rotation moves no part of the mesh.
    code: src/poseydon/features/reduce.py
    caption: The reduction hides these joints. The model does not see them.
    state: model view
```

## 4) The way back {#back data-state="model view" data-caption="New motion from the model, in the model view."}

The model makes a new clip in the model view. Three steps take it back into the user's file. Each
one undoes a part of the way out.

```parallax
kind: flow
layout: cards
steps:
  - id: expand
    label: RigRecord.expand
    text: Puts back each joint that the reduction hid. The clip now has all the joints of the prepared character.
    code: src/poseydon/export/rig.py
    caption: The hidden joints are back.
    state: prepared
  - id: restore
    label: RigRecord.restore
    text: Undoes each stage, the last stage first, with the recorded values. A generated clip has no values of its own. It gets the facing of the pose without animation, and rigid bones.
    code: src/poseydon/export/rig.py
    caption: Back in the user's axes and scale.
    state: source
  - id: write
    label: write
    text: Writes the clip into a copy of the user's own character file. The mesh and the materials stay as they are. Only the animation changes.
    code: src/poseydon/io
    caption: Back in the user's own file.
    state: source
```

Preparation can remove the top joint of a character, when that joint moves no part of the mesh. In a
BVH and in a GLB, the removed top joint comes back with the clip's own motion. An FBX holds it at its
place in the rest file. The rest file is the user's character file, held in the pose without
animation. A generated clip has no record of the removed joint. There, a GLB and an FBX hold it at
its place in the rest file. In a BVH, it follows the body.

FBX files go through the Autodesk SDK, not through Blender. Blender writes each rotation as three
angles, with less precision. It can write a wrong rotation when two rotation axes line up (gimbal
lock). On the Flamingo character, the top joint came out 4.76° wrong. Move the bar to compare.

```parallax
kind: compare
note: The picture shows the angle three times larger, so you can see it.
before:
  label: "FBX SDK: 0° wrong"
  tone: lead-1
  svg: |
    <svg viewBox="0 0 360 170"><line class="s0" x1="180" y1="98" x2="180" y2="70"/><line class="s0" x1="180" y1="70" x2="180" y2="48"/><line class="s0" x1="180" y1="48" x2="195" y2="67"/><line class="s0" x1="195" y1="67" x2="199" y2="89"/><line class="s0" x1="199" y1="89" x2="200" y2="97"/><line class="s0" x1="180" y1="98" x2="168" y2="125"/><line class="s0" x1="168" y1="125" x2="157" y2="152"/><line class="s0" x1="157" y1="152" x2="167" y2="152"/><line class="s0" x1="180" y1="48" x2="165" y2="67"/><line class="s0" x1="165" y1="67" x2="161" y2="89"/><line class="s0" x1="161" y1="89" x2="160" y2="97"/><line class="s0" x1="180" y1="98" x2="192" y2="125"/><line class="s0" x1="192" y1="125" x2="204" y2="152"/><line class="s0" x1="204" y1="152" x2="214" y2="152"/><line class="s0" x1="180" y1="27" x2="180" y2="18"/></svg>
after:
  label: "Blender: 4.76° wrong"
  tone: lead-2
  svg: |
    <svg viewBox="0 0 360 170"><line class="s0" x1="181" y1="98" x2="187" y2="71"/><line class="s0" x1="187" y1="71" x2="193" y2="50"/><line class="s0" x1="193" y1="50" x2="203" y2="72"/><line class="s0" x1="203" y1="72" x2="201" y2="94"/><line class="s0" x1="201" y1="94" x2="200" y2="102"/><line class="s0" x1="181" y1="98" x2="162" y2="122"/><line class="s0" x1="162" y1="122" x2="145" y2="145"/><line class="s0" x1="145" y1="145" x2="154" y2="147"/><line class="s0" x1="193" y1="50" x2="174" y2="64"/><line class="s0" x1="174" y1="64" x2="164" y2="84"/><line class="s0" x1="164" y1="84" x2="161" y2="92"/><line class="s0" x1="181" y1="98" x2="186" y2="128"/><line class="s0" x1="186" y1="128" x2="190" y2="156"/><line class="s0" x1="190" y1="156" x2="200" y2="158"/><line class="s0" x1="198" y1="29" x2="200" y2="20"/></svg>
```

```bash
poseydon export --format fbx
```

## 5) What does not come back exactly {#check data-title="Not exact by design" data-state="source" data-caption="Gold: what the round-trip test does not check. Blue: what it checks."}

Some parts do not come back exactly. This is by design. The round-trip test,
`tests/test_roundtrip.py`, does not check these parts:

- The floor joints above the hips, where preparation moved the top joint up, and their branches.
- The rotation of the top joint, where the reduction hid a joint into it.
- In a BVH and in an FBX, the rotation of a joint that preparation removed below a kept joint. The
  test checks its position in the BVH. The position is exact when `preproc.npz` holds it. A corpus
  prepared by an older version does not hold it. There, the test allows a small bound. It does not
  check a removed joint with no kept joint above it.
- In an FBX, a removed joint with no kept joint above it. The FBX holds a removed top joint at its
  place in the rest file.
- The rotation of each joint that the reduction hid. A still joint comes back within 0.5°, not
  exactly. A joint below it swings by the same angle. The test computes that swing, and checks the
  joint's position against it.

The test checks all other parts. These are the skeleton, the path of the top joint, the other
rotations and each kept joint's position.

</div>
</div>

<div class="parallax-end" data-label="Summary" markdown>

## In short {#in-short}

The round trip lets one model learn from characters of any shape. It gives each result back on the
user's own character.

1. [Preparation](#prepare) changes each clip to one standard form. Each stage writes down what it
   changed.
2. [The reduction](#reduce) hides the joints that carry no motion. It deletes nothing from the
   files.
3. [The way back](#back) undoes each step, last step first, with the values that the way out wrote
   down.
4. [A few parts](#check) do not come back exactly, by design. The round-trip test checks all the
   others.

So you can change the chain, or add your own stage, and the way back still works.

</div>
