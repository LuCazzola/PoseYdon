---
description: How do you use the parts of PoseYdon in your own Python code?
hide:
  - toc
---

# PoseYdon in Python

Code: `src/poseydon/rig.py`, `src/poseydon/pipeline.py`

You can use each part from your own code, with no config and no prepared corpus.
{ .px-lead }

## A character and a pipeline { data-kicker="The two objects" }

Two objects do most of the work, and both come from `poseydon`:

- `Rig` holds what the toolbox knows about one character.
- `MotionPipeline` loads a checkpoint, and makes or edits clips in memory.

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

You can also make the manifest in Python, with the keys of the file.

```python
from pathlib import Path
from poseydon import Rig

folder = Path("character")
manifest = {
    "skeleton": "Biped",
    "facing": {"hips": {"right": "RThigh", "left": "LThigh"},
               "shoulders": {"right": "RArm", "left": "LArm"}},
    "foot_joints": ["LFoot", "LToe", "RFoot", "RToe"],
    "promote_root": "Hips",
}
rig = Rig.from_files(folder / "rest.bvh", sorted(folder.glob("*.bvh")), manifest)
```

- `skeleton` is the name of the character.
- `facing` names pairs of a right and a left joint. `None` says that the character has no left and right.
- `foot_joints` names the feet.
- `promote_root` names the joint that carries the body, when the file starts at a locator on the ground.
- `up_axis`, for example `"+Z"`, is for a file that is not Y-up.
- `SkeletonManifest` from `poseydon.core.skeleton` holds the same as an object. Its `name` is the key `skeleton`.
- Its `facing` is a tuple of `FacingPair(right=..., left=...)`.
- A value of the wrong kind is an error when you make the object. The error names the character.
- A joint that the character does not have is an error when you make the `Rig`.
- `MotionPipeline.rig` takes the file, the mapping and the object too.
- The key `base`, which starts a manifest from another file, works in files only.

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
  in-betweens, blends and retargets. AnyTop refuses to blend and to retarget, with an error.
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
- `inbetween` needs `encode` too when your model has `clean_motion` in `requires`.
- When `encode` has an argument `masks=None`, a blend gives it the masks of the clip. An in-between gives it the masks
  of the sample. A retarget gives none.
- A registration is needed only for a short name in a YAML file or on the command line.

You can also prepare a whole dataset from Python, and you write no YAML. This example reads the files
`raw/source/Quad/*.bvh` and writes the folder `corpus`.

```python
from poseydon import api, config
from poseydon.core.skeleton import FacingPair, SkeletonManifest
from poseydon.features import DEFAULT_FEATURES
from poseydon.rig import DEFAULT_CONTACT, DEFAULT_NORMALIZE, DEFAULT_PREPARE

quad = SkeletonManifest(name="Quad", rest_pose="rest.bvh", up_axis="+Z", ground="joints", tags=("quadruped",),
    facing=(FacingPair(right="RHindLeg", left="LHindLeg"), FacingPair(right="RFrontLeg", left="LFrontLeg")),
    foot_joints=("LFrontFoot", "RFrontFoot", "LHindFoot", "RHindFoot"))
paths = config.Paths(raw="raw", root="corpus", rigs="corpus/rigs", index="corpus/index.jsonl")
data = config.DataConfig(
    paths=paths, source="bvh_files", prepare=[*DEFAULT_PREPARE[:-1], {"type": "ground", "mode": "mesh"}],
    reduce=["drop_still", "drop_end_sites", "fold_into_root"],
    labels=config.Labels(joint_names="humanize", contact=config.Contact(**DEFAULT_CONTACT)))
features = config.FeaturesConfig(blocks=DEFAULT_FEATURES, normalize=DEFAULT_NORMALIZE)
clips, build = api.prepare(config.CorpusConfig(data=data, features=features), manifests=[quad])
```

- `manifests` takes one manifest for each character, as a mapping or a `SkeletonManifest`.
- `prepare` writes each one to `corpus/rigs/<Rig>/manifest.yaml`. Thus the corpus is the same as one made from files.
- A file there that says something else stays, and the call stops.
- `prepare` also prepares the characters that the folder already holds. `rigs=` names fewer.
- `splits={"Quad__turn": "test"}` holds the clip `turn` of `Quad` out of training, in its label file
  `corpus/clips/<Rig>/<action>.yaml`. A split that you wrote there yourself stays: when the two differ, the call stops.
- The statistics of a character still come from all its clips.
- A call that finds no character is an error.
- `clips.warnings` and `build.failures` say what went wrong, such as a joint name that the character does not have.
  Then correct the manifest and delete the written file.

The last example is a whole training from Python, with no YAML. It trains AnyTop for two steps on the folder `corpus`.
Training does not read `raw`, the folder of the source files.

```python
from poseydon import api, config, configure
from poseydon.features import DEFAULT_FEATURES
from poseydon.models import AnyTop
from poseydon.rig import DEFAULT_CONTACT, DEFAULT_NORMALIZE, DEFAULT_PREPARE

paths = config.Paths(raw="raw", root="corpus", rigs="corpus/rigs", index="corpus/index.jsonl")
data = config.DataConfig(
    paths=paths, source="bvh_files", prepare=[*DEFAULT_PREPARE[:-1], {"type": "ground", "mode": "mesh"}],
    reduce=["drop_still", "drop_end_sites", "fold_into_root"], corpus="per_rig_directory",
    labels=config.Labels(joint_names="humanize", contact=config.Contact(**DEFAULT_CONTACT)),
    loader=config.Loader(batch_size=4, num_workers=0, window={"type": "random_crop", "length": 16}))
setup = config.TrainConfig(data=data, process="gaussian", losses={"simple": 1.0},
    features=config.FeaturesConfig(blocks=DEFAULT_FEATURES, normalize=DEFAULT_NORMALIZE),
    model=configure(AnyTop, d_model=64, n_layers=2), conditioners=["topology", "tpose", "norm_stats"],
    trainer=config.Trainer(max_steps=2, accelerator="cpu"), optimizer=config.Optimizer(learning_rate=1e-4))
run = api.train(setup, out="runs")
```

A slot is a field that makes an object, such as `model`, `source` or each item of `prepare`.

- A slot takes a name, a mapping with `type`, or `configure(Class, ...)`.
- The class can be your own, and it needs no registration.
- A corpus layout or a joint-name labeller of your own is the exception. Register it.
- A preparation stage or a reduce rule of your own needs a `name` in its class.
- `losses` takes a loss class as a key, such as `{"simple": 1.0, MyLoss: 0.5}`.
- A slot refuses a finished object, such as `AnyTop(...)`. A model needs the feature width of the corpus, and the recipe
  records the arguments.
- The checkpoint records your class as `module:Class`, for example `mine:MyModel`.
- To read that checkpoint in another program, import the module first. The library never imports it for you.
- A class that you define in the script itself is recorded as `__main__`. Other programs cannot find it, so put it in a
  module.
- The recipe records `prepare` and `reduce`. Give the chain and the rules that prepared the corpus.
