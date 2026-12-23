---
description: Which numbers does the model read for each joint, and how do clips of different shapes share one batch?
---

# Motion representation

Code: `src/poseydon/core`, `src/poseydon/features`, `src/poseydon/data`, `configs/features/default.yaml`

The model never reads a file. It reads a block of numbers: one row of 15 for each joint, at each frame.
{ .px-lead }

Chapter 2 left the clip in the standard form, on disk.
This chapter follows it into the model: which numbers, why those, and how clips of different shapes share one batch.

```parallax
kind: flow
title: "From disk to model, in five moves. Each box is one section below. F frames, J joints, D numbers per joint, B clips in a batch, T frames in a window."
steps:
  - id: animation
    label: Animation
    note: (F, J, 4) + (F, J, 3)
  - id: reduce
    label: Reduce
    note: J → fewer joints
  - id: features
    label: Features
    note: (F, J, 15)
  - id: normalize
    label: Normalize
    note: per character
  - id: window-batch
    label: Window, batch
    note: (B, J, D, T)
```

## One clip, a few arrays { data-kicker="1 · On disk" }

A clip is an `Animation`: joint rotations as quaternions (F, J, 4), and joint positions (F, J, 3).
Bone offsets are (J, 3), and parents (J). Joint 0 is the root, and its position is the path of the whole body.

Before any feature is made, the clip becomes a rigid body animation. Only the root moves, so bone
lengths stay fixed. The object checks this when it is built. A BVH file can move any joint, and each
Biped character of Truebones does. So the reader keeps every move, and this separate step makes the
bones rigid. Every dataset config pins the other joints to their rest offsets. Ingest never cuts a
clip into pieces.

With `joint_translation: fit`, the stage `enforce_rigid` fits these offsets on the character's clips instead.
A generated clip then comes back with them in a GLB or FBX, or on joints with position channels.
No config turns this on.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 440 170" role="img"
     aria-label="Four arrays. Rotations (F, J, 4) and positions (F, J, 3) exist for each frame. Offsets (J, 3) and parents (J) exist once.">
<path class="s1 faint" d="M30,30 H20 V120 H140 V110"/>
<path class="s1 faint" d="M180,30 H170 V120 H290 V110"/>
<rect class="f1 faint" x="30" y="20" width="120" height="90" rx="6"/>
<rect class="s1" x="30" y="20" width="120" height="90" rx="6"/>
<rect class="f1 faint" x="180" y="20" width="120" height="90" rx="6"/>
<rect class="s1" x="180" y="20" width="120" height="90" rx="6"/>
<rect class="s6" x="330" y="20" width="90" height="48" rx="6"/>
<rect class="s6" x="330" y="76" width="90" height="48" rx="6"/>
<text class="mono md" x="42" y="62">rotations</text>
<text class="note mono sm" x="42" y="84">(F, J, 4)</text>
<text class="mono md" x="192" y="62">positions</text>
<text class="note mono sm" x="192" y="84">(F, J, 3)</text>
<text class="mono md" x="342" y="42">offsets</text>
<text class="note mono sm" x="342" y="60">(J, 3)</text>
<text class="mono md" x="342" y="98">parents</text>
<text class="note mono sm" x="342" y="116">(J)</text>
<text class="note mono sm" x="20" y="156">joint 0 = root: its position is the body's path</text>
</svg>
</div>

## The model sees fewer joints than the file has { data-kicker="2 · Reduction" }

A joint leaves the model's view when it is still. Over every clip of its character, it stays within 0.5° of its first rotation.
Every joint below it stays still too. A zero-length end site leaves as well, when it is still.
Feet and the left and right joints that give the facing always stay.
Each dataset config picks these rules: Truebones uses them, Objaverse and UniMate do not.

Reduction is a lens, not an edit. The corpus keeps every joint, and export puts each removed joint back at its fixed rotation.

A generated clip cannot move a still joint. No clip of the character moves it either.

A joint with no length sits exactly on its parent. Truebones characters have ten or more of them. They would add about
a fifth to the block of numbers, with columns that repeat a neighbour.

The numbers decide which tips can leave. In the `rot6d_joint` form, each joint stores its own rotation, so a tip that
turns stays. In the `rot6d_bone` form, a joint stores the rotation of its parent. So a tip that is the only child of
its parent stays too.

A joint with no length in the middle of the skeleton can only merge into its parent. The merge turns the parent, and
with it each other child of the parent.
It also replaces the parent's own rotation, which is lost. So PoseYdon merges only the single child of the root.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 440 190" role="img"
     aria-label="A four-legged skeleton. Its still tail and its end site are grey and dashed: out of view.">
<path class="s6 dash" d="M120,90 L80,70 L55,62"/>
<path class="s6 dash" d="M359,34 L366,29"/>
<path class="s6 s0" d="M120,90 H300 L341,51"/>
<path class="s6 s0" d="M140,90 L135,150 M170,90 L175,150 M270,90 L265,150 M290,90 L295,150"/>
<circle class="s6 s0" cx="350" cy="42" r="12"/>
<circle class="s6 dash" cx="371" cy="25" r="5"/>
<text class="note mono sm" x="20" y="40">still tail: out of view</text>
<text class="note mono sm" x="230" y="16">end site: out of view</text>
<text class="note mono sm" x="20" y="182">dark: in view · grey, dashed: out of view</text>
</svg>
</div>

## 15 numbers per joint, in five blocks { data-kicker="3 · Features" }

Select a block to read what it holds. Every block has the shape (F, J, width).
The heading block is filled only on the root. It holds the cosine and sine of the facing angle, so the model never learns across a wrap-around.

The README still says 13. That was the set before the heading block.

```parallax
kind: cells
groups:
  - id: ric-pos
    label: ric_pos
    width: 3
    tone: lead-1
    text: Joint position with the root's ground position removed, turned so the body faces +Z.
    code: src/poseydon/features/kinematics.py
  - id: rot6d-joint
    label: rot6d_joint
    width: 6
    tone: deep
    text: The joint's own rotation, as two columns of its rotation matrix. The root's is in the heading frame.
    code: src/poseydon/features/kinematics.py
  - id: heading
    label: heading
    width: 2
    tone: accent
    text: Cosine and sine of the facing angle. Root only; zero on every other joint.
    code: src/poseydon/features/kinematics.py
  - id: local-vel
    label: local_vel
    width: 3
    tone: lead-2
    text: Movement since the last frame, turned with the body so it faces +Z. Costs the last frame of the clip.
    code: src/poseydon/features/kinematics.py
  - id: foot-contact
    label: foot_contact
    width: 1
    tone: muted
    text: 1 when a foot joint is slow and low, else 0. Zero on joints that are not feet. Costs the last frame, as velocity does.
    code: src/poseydon/features/contact.py
```

## Normalized per character, fixed at prepare time { data-kicker="4 · Statistics" }

Each character has its own mean and spread for each joint and number.
They are taken over every frame of every clip, and saved in `stats.npz`.
Training loads them and never fits them again. A mismatch with the feature list is an error.
A character whose clips all have one frame gets no statistics. `poseydon prepare` reports it as failed.

Two rules show in the figure. A spread below 1e-4 counts as 1.0, so a still channel is not blown up.
Foot contact stays 0 or 1: it is neither centred nor scaled.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 440 210" role="img"
     aria-label="Two histograms. Before: wide and off-centre. After: centred on zero with unit spread. Below, a flat channel divided by 1.0, and foot contact left as 0 or 1.">
<line class="axis" x1="20" y1="140" x2="200" y2="140"/>
<line class="axis" x1="240" y1="140" x2="420" y2="140"/>
<path class="s3 dash" d="M334,40 V148"/>
<rect class="f1 faint" x="120" y="110" width="12" height="30"/>
<rect class="f1 faint" x="134" y="80" width="12" height="60"/>
<rect class="f1 faint" x="148" y="60" width="12" height="80"/>
<rect class="f1 faint" x="162" y="85" width="12" height="55"/>
<rect class="f1 faint" x="176" y="118" width="12" height="22"/>
<rect class="f1" x="300" y="110" width="12" height="30"/>
<rect class="f1" x="314" y="80" width="12" height="60"/>
<rect class="f1" x="328" y="60" width="12" height="80"/>
<rect class="f1" x="342" y="85" width="12" height="55"/>
<rect class="f1" x="356" y="118" width="12" height="22"/>
<text class="note mono sm" x="330" y="32">0</text>
<text class="note mono sm" x="20" y="164">before: one channel</text>
<text class="note mono sm" x="240" y="164">after: centred, unit spread</text>
<path class="s6" d="M20,193 H70"/>
<text class="note mono sm" x="80" y="198">spread &lt; 1e-4: ÷ 1.0</text>
<path class="s6" d="M240,200 H256 V186 H282 V200 H298"/>
<text class="note mono sm" x="308" y="198">contact: as is</text>
</svg>
</div>

## Cut when read, mixed by character { data-kicker="5 · Windows and batches" }

Windows are cut when a clip is loaded, never on disk. A fixed cut would split a dance at a random point.
Training takes a random window of 40 frames; a shorter clip comes whole.

By default a batch draws each character equally often. Without that, a Trex with 70 clips would drown a character with 4.
Each batch pads to its own largest joint count, and masks mark the padding.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 440 190" role="img" data-play="900"
     aria-label="A long clip with a 40-frame window over part of it. Below, a batch of 4 clips where the shorter skeletons are padded with grey joints.">
<rect class="f1 faint" x="20" y="24" width="400" height="18" rx="4"/>
<rect class="s3 px-pose" x="20" y="18" width="90" height="30" rx="5"/>
<rect class="s3 px-pose" x="78" y="18" width="90" height="30" rx="5"/>
<rect class="s3 px-pose" x="136" y="18" width="90" height="30" rx="5"/>
<rect class="s3 px-pose" x="194" y="18" width="90" height="30" rx="5"/>
<rect class="s3 px-pose" x="252" y="18" width="90" height="30" rx="5"/>
<rect class="s3 px-pose" x="310" y="18" width="90" height="30" rx="5"/>
<text class="note mono sm" x="20" y="66">one clip · a 40-frame window, new place at each read</text>
<rect class="f1" x="20" y="80" width="400" height="20"/>
<rect class="f1" x="20" y="104" width="300" height="20"/>
<rect class="f6 faint" x="320" y="104" width="100" height="20"/>
<rect class="f1" x="20" y="128" width="360" height="20"/>
<rect class="f6 faint" x="380" y="128" width="40" height="20"/>
<rect class="f1" x="20" y="152" width="220" height="20"/>
<rect class="f6 faint" x="240" y="152" width="180" height="20"/>
<text class="note mono sm" x="20" y="188">4 characters, joints padded to the largest (grey: masked)</text>
</svg>
</div>

## No fixed joint order { data-kicker="6 · Any shape" }

The model gets each skeleton as a map.
For every pair of joints, the map says how they relate: itself, parent, child, sibling, end effector or none.
It also says how far apart they are. The distance stops at 5 hops, so a centipede with 200 joints needs no 200 buckets.

The structure cannot say which limb is a tail. So each joint name also goes in as a word vector:
`BN_Tail_L_01` reads as a tail.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 220 170" role="img"
     aria-label="A six-joint skeleton: the root 0 in gold, joints 1 to 5 in blue. The grid beside it has its rows in this order.">
<path class="s6 s0" d="M70,85 L22,70 M70,85 L66,140 M70,85 H150 L154,140 M150,85 L192,42"/>
<circle class="f3" cx="70" cy="85" r="8"/>
<circle class="f1" cx="22" cy="70" r="6"/>
<circle class="f1" cx="66" cy="140" r="6"/>
<circle class="f1" cx="150" cy="85" r="6"/>
<circle class="f1" cx="154" cy="140" r="6"/>
<circle class="f1" cx="192" cy="42" r="6"/>
<text x="64" y="70">0</text>
<text x="14" y="58">1</text>
<text x="76" y="156">2</text>
<text x="136" y="76">3</text>
<text x="164" y="156">4</text>
<text x="202" y="40">5</text>
</svg>
</div>

```parallax
kind: matrix
title: "Hops between each pair of joints, capped at 5: the darker, the closer · gold row: the root"
labels: [0, 1, 2, 3, 4, 5]
mark: 0
shade: down
numbers: false
headers: false
rows:
  - [0, 1, 1, 1, 2, 2]
  - [1, 0, 2, 2, 3, 3]
  - [1, 2, 0, 2, 3, 3]
  - [1, 2, 2, 0, 1, 1]
  - [2, 3, 3, 1, 0, 2]
  - [2, 3, 3, 1, 2, 0]
```

## Three ways to read the output { data-kicker="7 · Back to motion" }

On real data the rotation numbers and the position numbers agree to 1e-9.
On model output they can differ by more than three bone lengths. So the way back must choose.

The **fk** reading uses only rotations: rigid and exact.
The **positions** reading uses the raw positions: bones stretch, and no BVH comes out.
The **positions_ik** reading fits the rigid skeleton to the positions in 150 steps.
Height comes back exactly; the path starts at the origin. The default is **positions_ik**, and a checkpoint records the choice.

The fit never reaches zero error. A bone that turns about its own axis moves no child, so positions alone do not show that
turn. On the Truebones clips, the mean error settles near 1% of a bone length. The worst joint is near 15%.

```parallax
kind: tabs
tabs:
  - label: fk
    lang: plain
    text: Rotations through forward kinematics.
    facts: "bone length: fixed · BVH: yes"
  - label: positions
    lang: plain
    text: The raw predicted positions.
    facts: "bone length: stretches · BVH: no"
  - label: positions_ik
    lang: plain
    text: Positions, then 150 steps of IK onto the rigid skeleton.
    facts: "bone length: fixed · BVH: yes"
```
