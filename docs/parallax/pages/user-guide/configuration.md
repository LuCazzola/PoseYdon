---
description: How do one YAML file, and one manifest per character, decide every stage?
hide:
  - toc
---

# Configuration

Code: `src/poseydon/config.py`, `src/poseydon/core/registry.py`, `src/poseydon/core/skeleton.py`, `configs`

What a character or a dataset needs lives in files, not in code. Two kinds of file decide every
stage of chapters 2 to 5.
{ .px-lead }

A YAML config describes a run: the data, the features, the model, the process. A manifest
describes one character: the facts its file does not record. This chapter opens both.

<div class="px-wide px-light" markdown>

```parallax
kind: choices
file: configs/train.yaml
file_note: one file per entry point
lang: yaml
text: |
  data: !include {data}
  features: !include features/default.yaml
  model: !include {model}
  process: !include process/gaussian.yaml
  trainer: !include trainer/default.yaml

  custom_imports: []
  conditioners: [topology, tpose, norm_stats, joint_names]
  {batch}
values:
  data: data/truebones.yaml
  model: model/modiffae.yaml
  batch: ""
note: The highlighted line in the file shows what each one changes.
groups:
  - id: way
    label: Three ways to change it
    pick: one-or-none
    options:
      - label: "--data unimate"
        text: "Group swap: the whole data block becomes configs/data/unimate.yaml."
        sets:
          data: data/unimate.yaml
      - label: "--model.type anytop"
        text: "Type switch: the model block starts again from the anytop preset, so no old argument leaks in."
        sets:
          model: model/anytop.yaml
      - label: "--data.loader.batch_size 32"
        text: "One value: a dotted path, read as YAML."
        sets:
          batch: "# data.loader.batch_size: 32   (was 16)"
```

</div>

## One file per character { data-kicker="1 · The manifest" data-figure="right" }

Each character has `rigs/<Rig>/manifest.yaml`. It names the left and right joint pairs and the
feet. It may also name the rest-pose clip and the up axis, +Y when it does not. A BVH file does
not record which way is up.

In Python, [a mapping with the same keys](python.md#own-python) does the same.
`poseydon.api.prepare` also [writes the file](python.md#own-python) from a manifest that you make in Python.

Joints are named, never numbered. Each read binds the names to the joint order of the file, so a
re-exported rig is not mirrored. A renamed or missing joint fails loudly. Truebones manifests are
written by hand. UniMate and Objaverse manifests are generated.

<div markdown="0">
<svg class="parallax-fig" viewBox="0 0 220 180" role="img" aria-label="The goat's skeleton with its left and right thighs in blue, its feet in gold, an up arrow and the ground line.">
<line class="axis" x1="10" y1="160" x2="210" y2="160"/>
<line class="axis" x1="206" y1="150" x2="206" y2="104"/>
<path class="axis" d="M201,110 L206,102 L211,110"/>
<text class="note" x="200" y="96" text-anchor="end">+Y up</text>
<path class="s6 s0" d="M38,80 L60,90 L150,88 L172,58"/>
<line class="s6 s0" x1="56" y1="124" x2="54" y2="156"/>
<line class="s6 s0" x1="72" y1="124" x2="74" y2="156"/>
<line class="s6 s0" x1="142" y1="88" x2="140" y2="156"/>
<line class="s6 s0" x1="152" y1="88" x2="156" y2="156"/>
<line class="s1" x1="60" y1="90" x2="56" y2="124"/>
<line class="s1" x1="68" y1="90" x2="72" y2="124"/>
<circle class="f3" cx="54" cy="156" r="5"/>
<circle class="f3" cx="74" cy="156" r="5"/>
<circle class="s6 s0" cx="178" cy="52" r="10"/>
</svg>
</div>

```yaml hl_lines="5 6 8"
skeleton: Goat
promote_root: Hips
facing:
  hips:
    right: Bip01_R_Thigh
    left:  Bip01_L_Thigh
foot_joints:
  - Bip01_L_Foot
  - Bip01_L_Toe0 …
tags: [quadruped, mammal]
```

## The life of one clip, written down { data-kicker="2 · The dataset file" data-figure="right" }

`configs/data/truebones.yaml` lists the path of a clip in order. It names the files, the prepare
steps, the clip filters, the reduction, the labels and the loader. Some clip filters run before
the prepare steps, on the source clip. Chapter 2, [the round trip](round-trip.md), walks the
prepare steps one by one.

A blacklist entry that matches no clip is an error, not a warning. A stale entry would hide a clip
the owner meant to drop.

```parallax
kind: cards
edge: left
titles: code
cards:
  - title: paths
    text: raw, root, rigs, index
    tone: muted
  - title: source
    text: fbx_cache or bvh_files
    tone: muted
  - title: prepare
    text: 9 steps that can be undone
    tone: lead-1
  - title: clips
    text: filters that keep windows
    tone: lead-1
  - title: reduce
    text: still joints, end sites
    tone: deep
  - title: labels
    text: joint names, contact
    tone: accent
  - title: loader
    text: batch 16, balanced, 40 frames
    tone: lead-2
```

## Register a class, then name it { data-kicker="3 · Your own parts" data-figure="right" }

Each slot has a registry (a table of named classes for that slot). A class joins it with one line,
and a config names it by `type:`. The registry turns the arguments of the class into the config
schema. So a wrong key fails when the file is read.

A module named in `custom_imports` that fails to import is an error too. A silently missing class
would surface later as an unknown name.

```python
from poseydon.models import MODELS, AnyTop

@MODELS.register("mine")
class Mine(AnyTop): ...
```

A config made in Python takes the class itself, as `configure(Mine, ...)`, and needs no registration.
[A training from Python](python.md#own-python) shows it.

```text hl_lines="2"
# in a config:  process: {type: gausian}
poseydon train: `process`: Couldn't find a choice class for 'gausian' in <class 'poseydon.core.registry.ProcessConfig'>
```
