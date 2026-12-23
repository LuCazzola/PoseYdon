---
description: How do you install PoseYdon, and make a first clip with it?
hide:
  - toc
---

# Getting started

Code: `src/poseydon/cli.py`, `pyproject.toml`, `configs/data/synthetic.yaml`

PoseYdon makes new motion for a character. A model learns from the clips of that character, and the result comes back in
the character's own file format.
{ .px-lead }

A clip is one animation of a character. The path from your clips to a new clip has six steps. Here you take them with a
small character that a script makes, because the install holds no motion file.

```parallax
kind: flow
title: From the install to a new clip. Select a box to go to its section.
steps:
  - id: install
    label: Install
    note: pip
    link: "#install"
  - id: files
    label: Character
    note: clips and manifest
    link: "#character"
  - id: prepare
    label: Prepare
    note: one standard form
    link: "#prepare"
  - id: train
    label: Train
    note: a checkpoint
    link: "#train"
  - id: sample
    label: Sample
    note: a new clip
    link: "#sample"
  - id: export
    label: Export
    note: walker.bvh
    link: "#export"
```

## Install it from the repository {#install data-kicker="1 · The command" }

One install gives you the `poseydon` command and the Python package. It needs Linux x86-64, Python 3.11 and git:

```bash
pip install "git+https://github.com/LuCazzola/PoseYdon"
poseydon list
```

`poseydon list` shows the parts that you can choose from, such as models and losses. Do the next steps in one empty folder.

## Make a small character {#character data-kicker="2 · The files" }

PoseYdon needs two things for each character:

- **Its clips.** Here they are BVH files. A BVH file holds a skeleton and its motion, as text.
- **Its manifest.** This small YAML file names what PoseYdon cannot guess:
    - the rest pose, a clip that holds the character without motion;
    - the feet;
    - a right and a left joint, which show where the character faces.

This Python script writes both, for a character with seven joints: `Walker`. Run it once, in the empty folder.

```python
from pathlib import Path
import numpy as np
from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.rotations import euler_to_quat
from poseydon.io.bvh import BVH

names = ("Hips", "Chest", "Head", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot")
parents = np.array([-1, 0, 1, 0, 3, 0, 5])
offsets = np.array([[0, 90, 0], [0, 40, 0], [0, 20, 0], [10, 0, 0], [0, -85, 0], [-10, 0, 0], [0, -85, 0]])
clips, rig = Path("data/_raw/synthetic/source/Walker"), Path("data/synthetic/rigs/Walker")
for folder in (clips, rig):
    folder.mkdir(parents=True)

for clip, speed, swing in [("rest", 0, 0), ("walk", 90, 25), ("jog", 160, 35), ("run", 240, 45), ("idle", 0, 3)]:
    time = np.arange(1 if clip == "rest" else 60) / 30
    turns = np.zeros((len(time), len(names), 3))
    turns[:, 3, 0] = swing * np.sin(6 * time)
    turns[:, 5, 0] = -turns[:, 3, 0]
    path = np.stack([0 * time, 0 * time + 90, speed * time], axis=1)
    motion = RigidBodyAnimation.from_root_motion(rotations=euler_to_quat(turns, "XYZ"), root_pos=path,
                                                 offsets=offsets, parents=parents, names=names, fps=30)
    BVH.from_animation(motion).write(clips / f"{clip}.bvh")
(rig / "manifest.yaml").write_text("""skeleton: Walker
rest_pose: rest.bvh
ground: joints
facing: {hips: {right: RightLeg, left: LeftLeg}}
foot_joints: [LeftFoot, RightFoot]""")
```

The script writes five clips: the rest pose and four moves. In each move, the two legs swing in opposite directions.

## Prepare the clips {#prepare data-kicker="3 · One standard form" }

Each vendor builds its characters with other axes and another scale. A model cannot learn from that mix. So `prepare`
changes each clip to one standard form, and records each change.

```bash
poseydon prepare --data synthetic
```

A config is a file that says which data and which parts a command uses. `synthetic` is a config that comes with the install,
and it reads the two folders that the script wrote. [The round trip](round-trip.md) shows each change.

## Train a model {#train data-kicker="4 · A checkpoint" }

Noise is random numbers added to the motion. The model sees each clip under noise, and learns to give back the clean clip.

```bash
poseydon train --data synthetic --model anytop --trainer debug --validation null \
  --conditioners "[topology, tpose, norm_stats]"
```

- `--model anytop` picks a model that can make a clip from noise alone.
- `--trainer debug` picks a short training: 5 steps on the CPU.
- `--validation null` turns off the test during training. That test uses characters that this folder does not have.
- `--conditioners` lists what the model gets beside the motion.

Here the model gets three conditioners: the map of the skeleton, the rest pose, and the statistics of the clips. The default
list also has the joint names, which need a file that you do not have yet.

The command writes a checkpoint, the file that holds the trained model. [Training](training.md) shows what happens in a step.

## Make a new clip {#sample data-kicker="5 · New motion" }

`sample` starts from noise, and the model turns it into motion. This command asks for one clip of 40 frames:

```bash
poseydon sample --data synthetic --model anytop --conditioners "[topology, tpose, norm_stats]" \
  --checkpoint runs/anytop-b4-d256/checkpoints/last.ckpt --skeleton Walker \
  --n_samples 1 --n_frames 40 --out samples
```

The model and the conditioners must be those of the training. If they differ, the command stops with an error.

## Put it back on the character {#export data-kicker="6 · Your own file" }

The new clip is in the standard form. `export` brings it back with the record that `prepare` made of its changes:

```bash
poseydon export samples/Walker__sample_000.anim.npz --corpus data/synthetic --rig Walker \
  --representation source --out walker.bvh
```

- `--corpus` is the folder of the prepared clips, the corpus. It also holds the records of `prepare`.
- `--rig` is the character that gets the clip.
- `--representation source` gives the character as in your files. Without it, you get the character in the standard form.

The file `walker.bvh` has the joints, the axes and the scale of the clips that the script wrote.

To look at the clip, open Blender and choose File > Import > Motion Capture (.bvh). Then select `walker.bvh`. The character
can move far out of the view: choose View > Frame Selected to find it.

The clip shows that the whole path runs. The motion is not good, because 5 steps are too few to learn it.

To train for longer, leave out `--trainer debug` and give another folder with `--out`. The default training takes 600,000
steps.

To use your own clips, write a manifest for each character and a config for the data. [Configuration](configuration.md) shows
both.
