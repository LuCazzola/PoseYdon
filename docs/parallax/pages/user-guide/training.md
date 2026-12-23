---
description: How does one loop train every mix of parts, and what does a run leave behind?
hide:
  - toc
---

# Training

Code: `src/poseydon/training`, `src/poseydon/process`, `src/poseydon/models`, `src/poseydon/losses`, `src/poseydon/conditioners`

Training is one loop. It covers every mix of noise process, model and losses.
{ .px-lead }

Chapter 3 ended with a batch of numbers. Here the model learns from it. It sees each clip under
noise and learns to give back the clean clip. There is no separate task for diffusion and for
latent diffusion; one task serves all.

```parallax
kind: flow
layout: ring
play: true
centre: one step
centre_note: 600,000 per run
steps:
  - id: clean
    label: Clean clip
    note: z0
  - id: noise
    label: Add noise
    note: corrupt(z0, t)
  - id: model
    label: Model
    note: predicts
  - id: estimate
    label: Clean estimate
    note: to_z0
  - id: losses
    label: Losses
    note: simple + geodesic
  - id: update
    label: Update
    note: AdamW
```

## Four slots, each with its own contract { data-kicker="1 · The parts a config picks" }

Each slot names a registered class. The defaults are filled. A slot never reaches into another.
The process knows nothing about motion, and the model decides how to use each input. A loss
that needs raw numbers also needs `norm_stats`, the conditioner that undoes the normalization.

<div class="px-wide px-bare" markdown>

```parallax
kind: cards
cards:
  - title: Noise process
    tone: lead-1
    chips: [gaussian, flow]
    picked: [gaussian]
    text: "Gaussian: 100 steps, cosine schedule, predicts the clean clip. Flow: a straight line from clip to noise, predicts the velocity."
  - title: Model
    tone: deep
    chips: [modiffae, anytop]
    picked: [modiffae]
    text: "AnyTop: attention over joints, shaped by the skeleton map, then over time. MoDiffAE, a model of its own: an encoder sums up the clean clip, one code per frame."
  - title: Losses
    tone: lead-2
    chips: [simple 1.0, geodesic 1.0, footskate, kl]
    picked: [simple 1.0, geodesic 1.0]
    text: "Each loss names the feature blocks it needs. The geodesic and foot skate losses compare raw motion: scaling each channel would bend a rotation."
  - title: Conditioners
    tone: accent
    chips: [topology, tpose, norm_stats, joint_names]
    picked: [topology, tpose, norm_stats, joint_names]
    text: Only a declared input is loaded and moved to the device. Joint names need a cache of word vectors, built once per corpus.
```

</div>

## Noise in, clean clip out, compare { data-kicker="2 · One step" data-figure="right" }

The first batch is special. It checks that each loss finds its blocks and each model finds its
inputs. A mismatch then costs one second, not one epoch. The check does not look at the space a
loss needs: a raw-space loss without `norm_stats` fails later.

Gradient clipping is off. Measured on real runs, it engaged on every step, so it was a leash, not
a guard.

```parallax
kind: flow
layout: down
steps:
  - id: prepare
    label: Prepare the clean clip and draw a noise level
    note: model.prepare(batch) · process.sample_t
  - id: corrupt
    label: Add noise at that level
    note: process.corrupt(z0, t)
  - id: predict
    label: The model predicts, with masks and inputs
    note: model(z_t, t, cond, masks)
  - id: to-z0
    label: Turn the prediction into a clean estimate
    note: process.to_z0(...)
  - id: losses
    label: Sum the weighted losses and step
    note: MotionTask.compute_losses
```

The same loop runs in your own Python. [Train in your own loop](python.md#own-python) shows it.

## A folder you can read { data-kicker="3 · What a run leaves" data-figure="right" }

The raw loss swings with the noise level drawn at each step. So the run also logs the loss split
into four noise bands, and per block and per character.

Every 25,000 steps, and once at the start, validation retargets fixed pairs. For example, it
puts the Flamingo onto the Scorpion. It logs foot skate and bone drift for each pair. It always
uses the DDPM sampler. It never stops the run.

```text
runs/modiffae-attn5-b16-d128/
├── recipe.yaml          # what sampling must match
├── checkpoints/
│   ├── epoch=…-step=25000.ckpt  # all kept
│   └── last.ckpt
└── retargets/step-N/g<scale>/
    └── *.npz  *.bvh  *.mp4
```

## A checkpoint remembers how it was made { data-kicker="4 · The recipe" data-box="muted" data-figure="right" }

Each checkpoint carries its recipe: features, conditioners, model, process, data folder and
reduction. Sampling compares its own config with the recipe and refuses a difference. A wrong
recipe would give plausible motion and no error. The figure shows the common case: sampling
defaults to AnyTop, and training to MoDiffAE. The error names the fix, `--model modiffae`.

The recipe also records the preparation chain and the contact thresholds. Sampling does not compare these two.

```parallax
kind: status
layout: list
labels: code
legend:
  match: deep
  refused:
    label: "differs: refused"
    tone: lead-2
items:
  - label: features
    state: match
  - label: conditioners
    state: match
  - label: model
    state: refused
  - label: process
    state: match
  - label: data root
    state: match
  - label: reduce
    state: match
```
