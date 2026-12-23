---
description: How do we know the way back is exact, and the motion right?
hide:
  - toc
---

# Verification

Code: `tests/test_roundtrip.py`, `tests/synthetic.py`, `tests/synthetic_glb.py`, `tests/test_verify.py`, `tools/verify`, `scripts/verify_motion.py`, `configs/verify/verify.yaml`, `src/poseydon/judge.py`

Verification is three checks on the motion that PoseYdon gives back: the round-trip test, the
motion verifier and the judges. They exist to find an error before it reaches the user's character.
{ .px-lead }

Chapters 2 to 6 followed the clip out and back. This chapter asks how we know the way back is
exact, and the motion right.

When a clip has a source, the rule is the same: compare with that source, which PoseYdon did not
make. A check is only worth something if its answer comes from outside the code it checks. A
generated clip has no source, so fewer checks apply to it.

```parallax
kind: flow
layout: tree
title: Each leg runs alone, so a failure names the leg that broke. The output file is then compared with the source.
steps:
  - id: source
    label: Source file
    note: the one witness, read as it came
  - id: reduction
    label: Reduction
    note: model view → expand → prepared clip
    value: within 1e-9
  - id: features
    label: Features
    note: model view → features → fk → model view
    value: within 1e-5
  - id: preparation
    label: Preparation
    note: prepared → undo each stage → source form
    value: within 1e-9
  - id: export
    label: Export
    note: model view → export → BVH, FBX or GLB file
    value: BVH 1e-5 · FBX, GLB 1e-4
```

## Four legs, each tested alone { data-kicker="1 · The round-trip test" }

The test sends each clip in and out, and compares the output file with the raw source. The
reduction and preparation legs never touch a file, so they agree within 1e-9 of the character's
size. The features leg agrees within 1e-5. A BVH file agrees within 1e-5, because it stores Euler
angles. An FBX or GLB file agrees within 1e-4, because its keys are 32-bit floats.

Each leg also runs alone, so a red test names the step that broke, not just "the round trip".

What the trip drops by design is not asserted. One example: the locator chain above a promoted
root (the moving joint made the new root), which never moves.

```parallax
kind: cards
layout: stack
cards:
  - title: Two hand-made corpora
    text: "One is BVH written by hand: a locator root, a Z-up source, a posed rest, stretch, a still joint, end sites, a zero-length child. The other is GLB built byte by byte. Each variation states its outcome: kept, cut, dropped, or some joints removed."
  - title: What runs on every change
    text: Lint, the tests on the BVH corpus, the round trip on the GLB corpus, and the motion verifier on two GLB characters. CI has no FBX SDK and no licensed data, so the FBX tests skip there, with a note that says so.
```

## A second opinion with its own laws { data-kicker="2 · The motion verifier" }

The verifier judges an FBX or a GLB file against the vendor's character. Its laws never import the
code they check: a shared bug would make them agree with the bug. Blender reads each file too, but only as
a side check; Blender's reader is not the truth.

An FBX file is read with the Autodesk SDK. A GLB file is read with PoseYdon's own reader, which needs
nothing else. That reader has blind spots:

- The code that writes a GLB uses the same reader. Only Blender (C6) can show an error common to both.
- A mesh point that no bone moves stays at its place in the file. The verifier does not see when an
  armature (the node above the bones) moves or scales it. C1 counts such points.
- Blender does not reproduce an armature that is mirrored or scaled unevenly. It can also give
  another number of mesh points. C6 can then be red on a correct GLB file.

An allowance is a budget the owner sets for one check, joint and file. It turns a FAIL inside that
budget into ALLOWED. The verifier reads the prepared clip from disk, so a change to the
preparation is judged only after a rebuild.

<div class="px-wide" markdown>

```parallax
kind: status
title: Verdicts rank FAIL, NOT RUN, ALLOWED, PASS. The command exits 0 only for PASS or ALLOWED. A test applies 25 deliberate faults, such as a flipped limb or a 30° twist, and each one must turn the verifier red.
modes: [A-file-from-the-round-trip, A-generated-file]
legend:
  runs: lead-1
  not-applicable: muted
items:
  - label: C1
    text: "Inventory: every joint, mesh and clip is there."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: runs
  - label: C2a
    text: "Skin: the mesh follows the bones."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: runs
  - label: C2b
    text: "Fidelity: the motion obeys the laws, against the source."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: not-applicable
  - label: C3
    text: "Placement: the standard form is where it should be."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: not-applicable
  - label: C4
    text: "Zero pose: the rest pose matches the manifest's."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: not-applicable
  - label: C5
    text: "Limits: nothing beyond the character's own clips."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: runs
  - label: C6
    text: "Second reader: Blender reads the file too. Never in the verdict."
    states:
      A-file-from-the-round-trip: runs
      A-generated-file: runs
```

</div>

## Is the new motion any good? { data-kicker="3 · The judges" data-box="lead-2" data-figure="right" }

For a generated clip there is no source to compare with. Four checks still run, and three do not
apply. The limits are the largest values in the character's own vendor clips, times 1.1. They
catch a flipped limb, not a knee bent 30° too far. For a GLB character they do not cover the joints that
PoseYdon does not animate.

`poseydon judge` asks six questions of a clip, with no reference clip and no person.

| Judge | Question | Unit |
|---|---|---|
| `foot_skate` | Does a planted foot slide? | bone lengths per frame |
| `bone_length_drift` | Do the bones keep the character's lengths? | bone lengths |
| `ground_penetration` | Does a joint go below the ground? | bone lengths |
| `jitter` | Do the joints shake? | bone lengths per frame |
| `frozen_motion` | Does the clip move at all? | bone lengths |
| `root_teleport` | Does the root jump from one frame to the next? | bone lengths per frame |

One bone length is the mean length of the character's bones.

```bash
poseydon judge samples/Dog__sample_000.anim.npz --corpus data/truebones
```

Each answer is one JSON line: the clip, the judge, the value, the threshold, and pass or fail. The
command exits 1 when a clip fails.

A judge with nothing to measure on a character gives no line. `foot_skate` needs the feet that the character's manifest names.

Each judge has a first threshold. To measure the thresholds on your own corpus, run this command:

```bash
poseydon judge --calibrate --corpus data/truebones --out thresholds.yaml
```

A measured threshold is a value that 99% of the corpus's own clips pass. To judge with the file, add
`--thresholds thresholds.yaml` to the command. Sometimes the measured value of a judge is almost zero.
That judge then keeps its first threshold, and the file says `source: default`.

A judge with nothing to measure gets no threshold in the file. The file names it under `not_calibrated`.

To judge a trained model, give the command its checkpoint or its run folder:

```bash
poseydon judge --checkpoint runs --corpus data/truebones --rig Dog --out judged
```

The command takes the newest checkpoint under a folder. It generates two clips for each character and judges them.
`--n-samples` sets another number of clips.

The folder `judged` gets the clips, `verdicts.jsonl` and the file counts.txt. It must be new or empty. Without
`--out`, the command prints the verdicts and writes no file.

The command counts the verdicts of each judge. One count line is `jitter: 2 clips, 2 passed, 0 failed`.
The command exits 1 when a clip fails.

The count line also says how many clips the judge did not judge, and why. One such line is
`foot_skate: 0 clips, 0 passed, 0 failed, 2 not judged: the rig names no feet`.

A folder with no checkpoint gives a message and exit code 0. A clip takes about 5 seconds to make on a CPU.
On a large corpus, name the characters with `--rig`.

To judge the written clips again, a model trained with `rot6d_bone` needs `--layout rot6d_bone`.

A clip with rotations from `poseydon sample` has rigid bones. Bone-length drift finds other files,
such as one whose joints translate.

```parallax
kind: status
layout: list
items:
  - label: checks that run
    value: C1 C2a C5 C6
  - label: not applicable
    value: C2b C3 C4
  - label: quality judges
    value: 6
  - label: corpora with measured thresholds
    value: 1
    tone: lead-2
```
