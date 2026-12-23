---
description: How does one sampling loop generate, in-between, blend and retarget?
hide:
  - toc
---

# Operations

Code: `src/poseydon/sampling`, `src/poseydon/sampling/controls`, `src/poseydon/ops`, `configs/sample.yaml`

Every operation runs the same sampling loop. What changes is what its controls hold fixed at each step.
{ .px-lead }

Chapter 4 left a trained model. A sampler starts from pure noise and removes a little at each
step. A control, a small hook, can change the clip or the model's input before or after each
step. The model decides which operations run: AnyTop generates and in-betweens, and MoDiffAE
in-betweens, blends and retargets.

<div class="px-wide px-light" markdown>

```parallax
kind: cells
title: "Gold: held fixed by the control. Blue: made by the model. Stripes: noise still to remove. Each cell is a group of frames."
selected: in-between
steps: 100
run: Run the sampler
slider: noise left
key: words
legend:
  N:
    label: made by the model
    tone: lead-1
  K:
    label: held by the control
    tone: lead-2
  S:
    label: the source, encoded once
    tone: lead-2
    fixed: true
  B:
    label: a mix of two summaries
    ramp: [lead-1, accent]
cases:
  - label: generate
    text: A new clip for one character, from noise alone. No control holds anything.
    rows:
      - label: new clip
        cells: NNNNNNNNNNNNNNNNNNNNNNNN
  - label: in-between
    text: Keep a set number of first and last frames of a clip; fill the middle. After each step the control writes the known frames back, with noise to match that step.
    rows:
      - label: clip
        cells: KKKKNNNNNNNNNNNNNNNNKKKK
  - label: blend
    text: Encode two clips, then mix their summaries frame by frame along an ease curve. The clip turns from the first action into the second.
    rows:
      - label: A → B
        cells: BBBBBBBBBBBBBBBBBBBBBBBB
  - label: retarget
    text: Encode an action on one character, and pin that summary while the model makes the motion on another character. The summary is pooled over joints, so it says what is done, not by which joints.
    rows:
      - label: source action
        cells: SSSSSSSSSSSSSSSSSSSSSSSS
      - label: target
        cells: NNNNNNNNNNNNNNNNNNNNNNNN
```

</div>

## Sampler, control, operation { data-kicker="1 · Three separate parts" data-figure="right" }

The **sampler** walks from noise to motion: DDPM, DDIM or Euler. The **control** acts before and
after each step. The **operation** is the verb a user asks for; it picks the controls and runs
the sampler. The `operation` key of `configs/sample.yaml` names the verb by its `type`, as in
`--operation {type: inbetween, ...}` or `{type: blend, ...}`.

In the reference code, blending lived inside the model's forward pass. There, in-betweening could
not be reached at all. Here a new task is usually one control and a thin operation.

```parallax
kind: cards
layout: list
cards:
  - title: DDPM
    text: Samples each step from the posterior. The retarget check in training always uses it, and so does the retarget command.
  - title: DDIM
    text: Fewer, strided steps; the default, with 100. Its eta is 0 or more. At 0 it adds no randomness; at 1 it adds the noise of DDPM.
  - title: Euler
    text: For the flow process only, from t = 1 to 0. A sampler of the wrong family stops with a TypeError.
```

## How hard the model follows its input { data-kicker="2 · Guidance" data-figure="right" }

With guidance, the model runs twice per step: once with its input and once with it dropped. The
result is without + w × (with − without). Above 1, w moves the result past the first answer, away
from the second.

At w = 1 nothing changes and nothing extra runs. At any other w, MoDiffAE needs training with its
input dropped now and then. Otherwise sampling stops with an error. AnyTop ignores the drop, so
guidance changes nothing on it.

```parallax
kind: plot
x:
  label: the guided result on a line where the answer without input is 0 and the answer with input is 1
  min: 0
  max: 3.5
marks:
  - label: without · 0
    x: 0
    tone: muted
  - label: with · 1
    x: 1
    tone: lead-1
  - label: w
    x: w
    tone: lead-2
param:
  name: w
  label: scale w
  min: 1
  max: 3.5
  step: 0.1
  value: 2.5
```

## Neither model does all four { data-kicker="3 · Which model does what" }

Blend and retarget work on a summary of a clip, so they need a model that can make one. AnyTop
cannot, and blend or retarget on it stops with a TypeError. MoDiffAE has no path to generate from
nothing: it asks for a clean clip and stops with a KeyError.

<div class="px-wide" markdown>

```parallax
kind: matrix
labels: [generate, in-between, blend, retarget]
columns: [Operation, AnyTop, MoDiffAE, Writes]
tones:
  yes: lead-1
  no: lead-2
rows:
  - [yes, no, "`<Rig>__sample_NNN.positions.npy, .anim.npz, .bvh`"]
  - [yes, yes, "`the same sample files`"]
  - [no, yes, "`the same sample files`"]
  - [no, yes, "`<Rig>_<action>__to__<Target>.npz, .anim.npz, .bvh, .mp4`"]
```

</div>

For an in-between, MoDiffAE makes a summary of the kept frames only. Its encoder does not see the frames to fill.
A summary of the whole clip would give the old middle back.

With the default training settings, the encoder never saw hidden frames in training (`masking.frames` is 0). No check
here judges the quality of the new middle.

Two more facts a reader meets early. Sampling with no checkpoint runs an untrained model with only
a warning. `poseydon retarget` writes a clip that is one frame shorter than its source.
`MotionPipeline.retarget` keeps the length of the source.

All four operations also run from your own Python. `MotionPipeline` has the methods `generate`, `inbetween`,
`blend` and `retarget`. Each method returns the clip in memory. `MotionPipeline` refuses to generate with MoDiffAE.
With that model, its method `generate` raises a ValueError before it samples.

Each method takes your own controls as `controls=[...]`. They run at each step, after the controls of the operation.
To replace the sampler, the process or the model, set `pipe.sampler`, `pipe.process` or `pipe.model`.

`poseydon sample` and `poseydon retarget` run through the same `MotionPipeline`. When `poseydon sample` generates with
MoDiffAE, it still stops with the KeyError described above. See
[the same path in your own Python](python.md#own-python).
