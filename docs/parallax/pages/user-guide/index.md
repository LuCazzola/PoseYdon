---
description: What PoseYdon is, why it exists, and how its parts connect.
hide:
  - toc
---

![PoseYdon](../assets/logo.png){ .px-logo }

# A toolbox for neural motion, on characters of any shape

PoseYdon is a framework for deep motion synthesis and editing. It holds every part a motion
model needs. The path starts at the vendor's file, goes through a trained model, and ends on that same file.
{ .px-lead }

The parts are file readers, a preparation that can be undone, feature blocks and noise
processes. Models, losses, samplers and operations are parts too. A YAML config picks the parts and joins
them. Swap one, and the rest stays as it was.

## Every new dataset was a fork { data-kicker="Why it exists" }

MDM is where this field starts. Its code also fixes many choices in constants and forward
passes. The feature layout, the joint count, the skeleton data, the losses and the sampler are all fixed.

So each new dataset became a fork, and each experiment a patch. Two follow-up projects
prepared the same data in two slightly different ways. Nobody saw the difference until their
numbers disagreed.

PoseYdon keeps what that line of work got right: the diffusion formulation, the per-joint
representation and the graph-attention backbone. It rebuilds the rest as parts with clear
contracts.

## One clip's path through the toolbox { data-kicker="How the parts connect" }

Select a stage. The panel shows what it does, the code that does it and the files it writes.
Blue is the way in; gold is the way back.

<div class="px-wide" markdown>

```parallax
kind: flow
layout: row
selected: prepare
above:
  label: Configuration
  code: configs/
  text: names every stage below
  link: user-guide/configuration.md
below:
  label: Verification
  code: [tests, tools/verify]
  text: judge each arrow against the source file
  link: user-guide/verification.md
steps:
  - id: sources
    label: Sources
    tone: lead-1
    note: vendor files
    text: "An FBX, GLB or BVH file from a vendor, and one manifest per character. The manifest names what a file does not record: the up axis, the left and right joints, the feet and the rest pose. Joints go by name, never by number."
    code: src/poseydon/io
    fields:
      Writes: nothing yet
    link: user-guide/configuration.md
  - id: prepare
    label: Prepare
    tone: lead-1
    note: prepare · stage 1
    text: "Steps that can be undone bring every character to one standard form: Y up, facing +Z, centred, scaled and on the ground. Each step saves the values it fitted, so the way back can undo it."
    code: src/poseydon/build
    fields:
      Writes: clips/<Rig>/*.bvh · rigs/<Rig>/preproc.npz · report.json
    link: user-guide/round-trip.md
  - id: corpus
    label: Corpus
    tone: lead-1
    note: prepare · stage 2
    text: Each clip as a rigid animation in the standard form. Beside it are the skeleton with its reduction map, the feature statistics of the character, and one index row per clip.
    code: src/poseydon/build/pipeline.py
    fields:
      Writes: clips/<Rig>/*.npz · skeleton.npz · stats.npz · index.jsonl
    link: user-guide/representation.md
  - id: model-view
    label: Model view
    tone: lead-1
    note: at read time
    text: "Each time a clip is read: remove joints that never move, turn each joint into 15 numbers, normalize with the statistics of that character, and cut a window of 40 frames."
    code: [src/poseydon/features, src/poseydon/data]
    fields:
      Writes: "a batch: motion, masks, conditioning"
    link: user-guide/representation.md
  - id: train
    label: Train
    tone: lead-1
    note: train
    text: One loop for every mix of noise process, model and losses. A full run is 600,000 steps, with a checkpoint every 25,000 steps and the recipe it trains with.
    code: src/poseydon/training
    fields:
      Writes: runs/<run>/checkpoints/*.ckpt · recipe.yaml
    link: user-guide/training.md
  - id: operate
    label: Operate
    tone: lead-2
    note: sample · retarget
    text: "A sampler walks from noise to motion in 100 steps. A control holds what the task fixes: the ends of a clip, or the summary of an action. Sampling refuses a checkpoint whose recipe differs."
    code: [src/poseydon/sampling, src/poseydon/ops]
    fields:
      Writes: samples/<Rig>__sample_NNN.anim.npz · .bvh
    link: user-guide/operations.md
  - id: export
    label: Export
    tone: lead-2
    note: export
    text: The removed joints come back, then each preparation step is undone in reverse order. The file has the vendor's joint names and channels. An FBX character gets an FBX file.
    code: src/poseydon/export
    fields:
      Writes: <name>.bvh · .fbx · .glb
    link: user-guide/round-trip.md
```

</div>

## Swap one part, keep the rest { data-kicker="Parts, not flags" }

The noise process, the feature blocks and the model are separate objects. The config composes
them, so a change is one override on the command line.

A new feature list needs new statistics, but not a new corpus. The features come from the
stored animation each time a clip is read.

```parallax
kind: choices
text: "uv run poseydon train{process}{model}{blocks}"
values:
  process: ""
  model: ""
  blocks: ""
same: "# the defaults"
note: One rotation block is required. Contact and velocity each cost the last frame of a clip.
groups:
  - id: process
    label: Noise process
    pick: one
    options:
      - label: gaussian
      - label: flow
        sets:
          process: " --process flow"
  - id: model
    label: Model
    pick: one
    options:
      - label: modiffae
      - label: anytop
        sets:
          model: " --model anytop"
  - id: blocks
    label: Feature blocks
    pick: many
    count: "{n} numbers per joint"
    form: " --features.blocks [{picked}]"
    sep: ","
    bar: true
    options:
      - label: ric_pos
        width: 3
        tone: lead-1
      - label: rot6d_joint
        width: 6
        tone: deep
        fixed: true
        note: required
      - label: heading
        width: 2
        tone: accent
      - label: local_vel
        width: 3
        tone: lead-2
      - label: foot_contact
        width: 1
        tone: muted
```

## The same numbers as the work it builds on { data-kicker="Measured, not claimed" data-figure="right" }

During the port, parity tools ran this code and the published code with the same weights and
the same noise. The table shows how closely they agree.

Three changes are deliberate. The preparation can be undone, and normalization is centred per
channel. A guard also leaves near-constant channels unscaled.

| What was compared | Agreement |
|---|---|
| Features, 7 rigs, every block | `about 1e-6` |
| Foot contact | `bit-exact` |
| DDPM sampling, 200 frames × 100 steps | `2.97e-06 relative` |
| DDIM sampling, 200 frames × 100 steps | `8.39e-07 relative` |

## The same path in your own Python { #own-python data-kicker="Use it as a library" }

A `Rig` holds what the toolbox knows about one character:

- how its clips are prepared;
- which of its joints a model sees;
- the statistics of its features.

It needs a rest pose, a few clips and the manifest of the character. It needs no config and no
prepared corpus.

This example reads the folder `character`. It prepares one clip and turns it into features. Then it brings the
clip back onto the source rig.

```python
from pathlib import Path
from poseydon import Rig
from poseydon.io.bvh import BVH

folder = Path("character")
rig = Rig.from_files(folder / "rest.bvh", sorted(folder.glob("*.bvh")), folder / "manifest.yaml")
source = BVH.read(folder / "walk.bvh").to_animation()

prepared = rig.prepare(source)
features = rig.features(prepared, keep_last=True)
motion = rig.recover(features, like=prepared)
restored = rig.restore(motion, like=prepared)
BVH.from_animation(restored, channels=rig.source_channels).write("restored.bvh")
```

Features do not hold where a clip starts, nor which way it faces in the source file. The argument `like` takes both
from the prepared clip. It also gives back the translation of single joints, when the length of the clip is the same.

A generated clip has no source clip. Without `like`, it starts at the origin and faces as the rest pose does.

A velocity needs two frames, so features are one frame shorter than the clip. The option `keep_last` holds the
last pose for one more frame, and the length stays the same.

A rig made from files fits its statistics on the clips it gets. It stands the character on its lowest joint,
because files alone hold no mesh cache. A corpus can stand it on its mesh, at another height. For a model trained on such
a corpus, load the rig from that corpus with `Rig.load`.

A trained model makes new motion for your character. A checkpoint is the file that training saves. A
`MotionPipeline` needs only that file and the files of the character.

```python
from pathlib import Path
from poseydon import MotionPipeline

folder = Path("character")
pipe = MotionPipeline.from_checkpoint("model.ckpt")
rig = pipe.rig(folder / "rest.bvh", sorted(folder.glob("*.bvh")), folder / "manifest.yaml")

motion = pipe.generate(rig, frames=60, seed=0)
clip = rig.restore(motion)
```

The checkpoint records how its corpus was prepared. `pipe.rig` prepares the character the same way.

- `motion` stands on the joints the model sees. `rig.restore` brings it onto the source rig.
- Nothing is written to disk.
- The same seed gives the same clip.
- `poseydon sample` gives that clip too. It needs the same sampler and one sample. The rig must hold the statistics of the corpus.

Some characters and checkpoints need more:

- Some preparation chains read the skin of a character, as the chains of UniMate and Objaverse do. Load such a
  character from its prepared corpus with `Rig.load`.
- Import a component of your own before you call `from_checkpoint`.
- A checkpoint from before the chain was recorded needs `prepare=`.
- A checkpoint that was trained with joint names needs `joint_names=`. It is an `.npz` file with `names` and
  `embeddings`, one row for each joint. `configs/train.yaml` trains with joint names by default.
- Contact thresholds decide when a foot touches the ground. When a dataset sets its own, give them to `Rig.load` as
  `contact=`.
- AnyTop generates motion. MoDiffAE does not.

The same object also changes clips that you have. In-betweening keeps both ends of a clip and makes a new middle.
A blend moves from one clip into another. A retarget gives the motion of one character to another character.
This example reads a second character from the folder `other`.

```python
from pathlib import Path
from poseydon import MotionPipeline
from poseydon.io.bvh import BVH

folder, other = Path("character"), Path("other")
pipe = MotionPipeline.from_checkpoint("model.ckpt")
rig = pipe.rig(folder / "rest.bvh", sorted(folder.glob("*.bvh")), folder / "manifest.yaml")
walk, turn = (rig.prepare(BVH.read(folder / f"{name}.bvh").to_animation()) for name in ("walk", "turn"))
between = pipe.inbetween(rig, walk, head=10, tail=10)

pipe = MotionPipeline.from_checkpoint("autoencoder.ckpt")
blended = pipe.blend(rig, walk, turn)
second = pipe.rig(other / "rest.bvh", sorted(other.glob("*.bvh")), other / "manifest.yaml")
retargeted = pipe.retarget(second, walk, rig)
clip = second.restore(retargeted)
```

- `model.ckpt` is an AnyTop checkpoint, and it in-betweens. `autoencoder.ckpt` is a MoDiffAE checkpoint, and it
  blends and retargets. The other model refuses each operation with an error.
- Both checkpoints come from corpora that were prepared the same way. Thus one `Rig` serves both.
- Each result has as many frames as its input clip. A blend has as many frames as the shorter clip.
- In-betweening keeps the poses, the facing and the height of both ends.
- The kept frames can move by a few hundredths of the character's size. Set `pipe.reconstruct = "fk"` to keep them exactly.
- The path on the ground of the last frames follows the new middle.
- A blend of a clip from another character needs `reference_rig=` or `target_rig=`.
- `keep_last=False` gives the clip of `poseydon sample` or `poseydon retarget`, which is one frame shorter.
- To get that clip, use the same sampler as the command. For `retarget`, this is `DDPM`.

The next example trains a model in your own loop. Unlike the examples before it, it reads a prepared corpus.

```python
import torch
from poseydon.data.collate import collate
from poseydon.data.dataset import MotionDataset
from poseydon.losses import GeodesicLoss, SimpleLoss
from poseydon.models import AnyTop
from poseydon.process import GaussianDiffusion
from poseydon.training.task import MotionTask

dataset = MotionDataset.from_corpus("corpus")
losses = [("simple", 1.0, SimpleLoss()), ("geodesic", 1.0, GeodesicLoss())]
task = MotionTask(AnyTop(dataset.spec.dim), GaussianDiffusion(), losses)
optimizer = torch.optim.AdamW(task.parameters(), lr=1e-4)
for batch in torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate):
    optimizer.zero_grad()
    task(batch).backward()
    optimizer.step()
```

The folder `corpus` is the prepared corpus. It is `paths.root` of the data config that `poseydon prepare` reads.
The loop goes once through the clips of the split `train`.

The call `task(batch)` gives the total loss, and `task.compute_losses(batch)` gives each term. Before the first
step, `task.setup_checks(batch)` finds a missing model input or a missing feature block.

To keep the weights, call `torch.save(task.model.state_dict(), ...)`. To load them, call
`model.load_state_dict(torch.load(...))`. `poseydon sample` does not read such a file, because it takes a checkpoint
of `poseydon train`.

This loop differs from `poseydon train`:

- `from_corpus` leaves out the augmentations and the joint names that `configs/train.yaml` uses.
- `from_corpus` leaves out the blacklist of a dataset, so on Objaverse it reads clips that `poseydon train` drops.
- To drop the characters and clips you name, pass `index=CorpusIndex.load(...).without(...)`.
- The loop draws each clip once, and `poseydon train` draws each character equally often.
- The optimizer keeps PyTorch's own weight decay, and `configs/train.yaml` sets it to 0.

Each part can also be your own. This example is the file mine.py. It holds four parts: a model, a sampler, a control
and a loss.

```python
from poseydon.losses.base import LossTerm, element_mask, masked_mean
from poseydon.models import AnyTop
from poseydon.sampling import DDIM, Control

class MyModel(AnyTop):
    def __init__(self, feature_dim):
        super().__init__(feature_dim, n_layers=4)

class MySampler(DDIM):
    def sample(self, *args, **kwargs):
        return super().sample(*args, **kwargs).clamp(-4, 4)

class MyControl(Control):
    def after_step(self, z_t, t, cond):
        return 0.99 * z_t

class MyLoss(LossTerm):
    def __call__(self, x0_hat, x0, batch, aux):
        return masked_mean((x0_hat - x0).abs(), element_mask(batch))
```

- `MyModel` is a smaller AnyTop. A new network subclasses `Denoiser` and writes its own `forward`.
- `MySampler` keeps each normalized number of the result between -4 and 4. A new solver subclasses `Sampler`.
- `MyControl` pulls the clip a little toward the mean pose after each step.
- `MyLoss` is the absolute error, summed over the features of a joint. It is the mean over real joints and frames.

The next example uses the four parts. It needs no registration and no config.

```python
from mine import MyControl, MyLoss, MyModel, MySampler
from poseydon import MotionPipeline, Rig
from poseydon.data.collate import collate
from poseydon.data.dataset import MotionDataset
from poseydon.training.task import MotionTask

dataset = MotionDataset.from_corpus("corpus")
pipe = MotionPipeline.from_checkpoint("model.ckpt")
task = MotionTask(MyModel(dataset.spec.dim), pipe.process, [("mine", 1.0, MyLoss())])
loss = task(collate([dataset[0], dataset[1]]))

pipe.model, pipe.sampler = task.model.eval(), MySampler(steps=20)
rig = Rig.load("corpus", dataset[0].rig)
motion = pipe.generate(rig, frames=60, controls=[MyControl()])
```

- The model here has random weights, so its motion means nothing. Train `task` first, with the loop above.
- `corpus` must be prepared as the corpus of the checkpoint was. If not, `generate` stops with an error.
- A sampler must fit the noise process: DDIM and DDPM work with gaussian diffusion only.
- `eval()` turns dropout off. Call it on each model that you put into the pipeline.
- `inbetween`, `blend` and `retarget` take `controls=` too. Your controls run after the controls of the operation.
- The pipeline gives your model the inputs that the checkpoint was trained with. When your model requires another
  one, the method stops with an error that names it.
- `blend` and `retarget` need a model with a method `encode(x, cond)`. It returns the summary of the clip as one tensor,
  with its frames on the first axis. It can also return a tuple that starts with that tensor. Its `forward` must read
  the summary from `cond["z_sem"]`. A model that does not read it gives a clip that ignores the input clips.
- When `encode` has an argument `masks=None`, a blend gives it the masks of the clip. A retarget does not.
- A registration is needed only to name a part in a config.

## Follow one clip, chapter by chapter { data-kicker="How to read this guide" }

Each chapter opens one part of the toolbox, in the order a clip meets it. Read them in order:
each one starts where the last one stops.

<div class="px-wide px-bare" markdown>

```parallax
kind: cards
from: chapters
```

</div>
