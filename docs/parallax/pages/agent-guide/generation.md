# Generation contracts

Code: `src/poseydon/process`, `src/poseydon/models`, `src/poseydon/sampling`, `src/poseydon/ops`, `src/poseydon/conditioners`, `src/poseydon/losses`, `src/poseydon/training`

The contracts behind the [Training](../user-guide/training.md) and [Operations](../user-guide/operations.md)
chapters, at the level an agent changing them needs.

## Separate concepts, each with its own registry

The reference implementation (the published code this was ported from and measured
against) folds sampling, editing and the user-facing task into the model.
PoseYdon splits them into separate concepts, each with its own registry.

| Concept | Owns | Knows nothing about |
|---|---|---|
| Process (`src/poseydon/process`) | corruption, the prediction parameterization, `to_z0` back to a clean sample | motion, skeletons, features |
| Model (`src/poseydon/models`) | the denoiser, and its own latent if it has one | how a trajectory is solved |
| Sampler (`src/poseydon/sampling`) | solving the reverse trajectory | what is being edited |
| Control (`src/poseydon/sampling/controls`) | changing state or conditioning at each step | the user-facing task |
| Operation (`src/poseydon/ops`) | the verb: assembling inputs, picking controls, running a sampler | the network's internals, though it touches the model: `Operation.wrap_model` wraps it in a `GuidedDenoiser` when `guidance_scale` is not 1, and `Retarget.run`, `BlendClips.run` and `Inbetween.run` call `model.encode` through `semantic_latent` (`src/poseydon/ops/base.py`), a `TypeError` on a model without one (`src/poseydon/ops/retarget.py`, `src/poseydon/ops/blend.py`, `src/poseydon/ops/inbetween.py`) |

The last column is checked as imports: no layer imports a module that stands for what it knows nothing about
(`test_layers_know_nothing_of_what_they_ignore` in `tests/test_rules.py`; the map is in
[Testing](testing.md)). An operation still calls the denoiser contract in
`src/poseydon/models/base.py`, but no concrete network.

Every registered process and sampler is checked without a trained network
(`test_samplers_draw_the_data_distribution` in `tests/test_sampling.py`). For data drawn from one
Gaussian, the best possible denoiser has a closed form, which the test builds through the process's own
`corrupt` and `target`. Each process must recover a clean sample through `to_z0`. Each sampler that
accepts the process must then draw the data's mean and a spread no wider than the data's, and DDIM's
`invert` followed by `sample` must return the clips it started from. A strided DDIM ladder counts down
from the last step: counted up from 0, 20 steps on 100 started from unit noise at step 95, where the
cosine schedule still holds signal, and every sample's mean shifted by about 3%.

So a new motion task is usually one control plus a thin operation, not a new sampling
loop (`src/poseydon/ops/base.py`). Blending, for example, is the `latent_mix` control
rather than a method on the model. Its per-frame weights come from a schedule named in
the `SCHEDULES` registry (`static`, `linear`, `ease`), so a user's own schedule joins by
registering (`src/poseydon/sampling/controls/latent_mix.py`); an unknown name is a
`KeyError` that lists the registered ones. The schedule runs along the latent's frame
axis, `frame_dim`, which `Blend` and `LatentMix` share. It defaults to 0 because
MoDiffAE's semantic latent is `(T, B, 1, C)`, and a latent laid out otherwise passes its
own axis. `Blend`, like `Retarget`, raises a `TypeError` on a model with no `encode`
(AnyTop): nothing there reads the mixed latent, so sampling would return unblended motion.

`Operation.run` takes the caller's own controls as `controls=`, and they run after the
operation's (`src/poseydon/ops/base.py`). `MotionPipeline`'s four methods and
`MotionPipeline.run` take `controls=` and pass them on to it. An operation that overrides `run`
must pass them on. Before they sample, the four methods for a `Rig` call the model's
`check_conditioners`, so a replaced model that needs a conditioner the recipe has not is a
`ValueError`. `MotionPipeline.run`, which the commands call, does not call it.

## A config names clips, Python passes tensors

`poseydon sample` builds `operation:` from the config (`src/poseydon/api.py`) and hands it to
`MotionPipeline.run` (`src/poseydon/pipeline.py`), on a pipeline built by `MotionPipeline.from_config`.
A config cannot hold a tensor. So `inbetween` and `blend` are registered as thin operations that name
clips as `<rig>/<action>` and build the tensor-taking `Inbetween` and `Blend` at `run`
(`src/poseydon/ops/inbetween.py`, `src/poseydon/ops/blend.py`):

```yaml
operation: {type: inbetween, clip: Biped/walk, head: 8, tail: 8}
operation: {type: blend, reference: Biped/walk, target: Quad/hop, schedule: linear}
```

Before `run`, `sample` hands each clip over through `Operation.bind`, at full length and one row
per sample; the operation keeps its first `n_frames` and raises a `ValueError` on a shorter clip.
`inbetween` holds the clip's first `head` and last `tail` frames and samples on the clip's rig;
a `skeleton:` naming another rig is a `ValueError`. A sampler hands `Control.after_step` the level
the step brought the state to, so the held frames are re-noised to that level and written clean
after the last step, however strided the ladder.

For a model with `clean_motion` in `requires`, `Inbetween.run` encodes the held clip and pins that latent with
`LatentPin`: the frames to generate are 0, and `cond["temporal_valid"]`, built from the held frames, hides them.

`blend` encodes both clips with the sampling
model, so they may be of any rig, and samples on `skeleton:`. Its schedule takes no arguments
from a config, so `static` blends at its default `alpha` of 0.5. `retarget` writes three files
per run and keeps its own command, `poseydon retarget`.

## Latent operation is a subclass, not a config switch

A model that works on features inherits pass-through `prepare` and `restore` from
`Denoiser`. A latent model subclasses `LatentDenoiser`, whose `prepare` and `restore` call its
abstract `encode` and `decode`; the subclass implements those two (`src/poseydon/models/base.py`). No shipped model does: both AnyTop
and MoDiffAE are plain `Denoiser`s. MoDiffAE diffuses in feature space, and its semantic
encoder reaches the decoder as conditioning (`src/poseydon/models/modiffae.py`). The config never mentions
autoencoding, and a single `MotionTask` (`src/poseydon/training/task.py`) trains every
combination of model, process and loss.

`Retarget`, `BlendClips` and `Inbetween` read the latent through one function, `semantic_latent`
(`src/poseydon/ops/base.py`); `Inbetween` does so only for a model with `clean_motion` in `requires`. So a
`LatentDenoiser` works there as MoDiffAE does. This is what they need of a model:

- `encode(x, cond)` returns the latent as one tensor, or as a tuple with that tensor first (MoDiffAE adds its KL terms).
- Anything else is a `TypeError` that names the class.
- The first axis of the latent is the frames.
- A blend with another `frame_dim` reads that axis. `MotionPipeline.blend` has no such argument.
- An `encode` with an argument named `masks`, with a default, gets the clip's masks from a blend.
- An in-between passes it the masks of the sample.
- A retarget passes no masks.
- In an in-between, the frames to generate are 0 in `x`.
- `cond["temporal_valid"]` hides them, in place of a value of the caller, for `encode` only.
- `forward` gets a `z_t` in feature space, `(B, J, D, T)`.
- `forward` must read the latent at `cond["z_sem"]`.
- `decode` is not called.
- A model that ignores `z_sem` ignores the input clips. The operations cannot detect that.

The inherited `prepare` of a `LatentDenoiser` hands the result of `encode` to the process. The process wants the batch
on the first axis, and the operations want the frames there. A model for both overrides `prepare`.

## Losses always see a clean sample, checked against the spec

Whatever the network predicts (x0, epsilon, v or a velocity field), `Process.to_z0`
hands losses a clean sample, so structural losses work under any process. Each loss term
declares the feature blocks it needs and the space (raw or normalized) it needs them in.
`LossTerm.validate` checks the block names against the active `FeatureSpec` on the first
training step (`training_step` in `src/poseydon/training/lightning.py`). When the dataset has a
validation split, Lightning's sanity validation (`num_sanity_val_steps=2`, `src/poseydon/api.py`)
computes the losses on two validation batches before that step, so on such a dataset the losses run
before the check does. The space is not checked there, so a raw-space need without the
`norm_stats` conditioner fails later, when the loss first reads the block
(`src/poseydon/losses/base.py`).

A constant channel is stored with a spread of 1.0 (`_unscale_constants` in `src/poseydon/data/normalize.py`). The reference
adds 1e-6 to each spread and has no such guard. Without it, a joint that never rotates once reached the model at about 1e6.
That was so on 12 of the 73 Truebones rigs, and the `simple` loss was about 1e10. The 6D rotations were not centred then; they are now.
## Conditioning is declared

A conditioner owns its data path: `extract` reads a clip's payload and `collate` batches them, with
an optional default `encoder`. Moving to device is not the conditioner's: `Cond.to`
(`src/poseydon/core/batch.py`) moves every payload, nested ones included. Only the conditioners
listed under `conditioners:` are loaded. How a condition is injected is left to the model, because
injection is genuinely model-specific: AnyTop adds the T-pose as an extra frame and the joint-name
embeddings to each joint's token (`src/poseydon/models/anytop.py`). The batch contract
(`src/poseydon/core/batch.py`) mandates only motion, layout, masks and window origin.

Two maskers hide conditioning from MoDiffAE in training (`src/poseydon/models/modules/masking.py`). `MotionMasker`
hides parts of the clean clip, so the latent cannot carry a copy of its input. `ConditionMasker` hides the latent
itself, for classifier-free guidance. They are siblings, not a base and a subclass. One replaces input tokens and
needs the skeleton; the other replaces a pooled vector and knows nothing about skeletons. So guidance stays out of the
module that embeds the input.

MoDiffAE adds its latent through a gate per joint (`ConditionAttention` in `src/poseydon/models/modules/graph_backbone.py`), not
through cross-attention. Attention over one latent always gives it the weight 1.0, so it says nothing. The heads are
full-width, not slices of the channels: the gate already works per channel, so a slice would only see less.
## What is watched in training is what ships

`poseydon retarget` and the training-time `RetargetValidation` callback both end in `write_retarget`
(`src/poseydon/ops/retarget_run.py`). What a multi-day run reports on has to be the code path that
ships, or nobody can reproduce the report afterwards. Every sample of the library is drawn in
`run_operation` (`src/poseydon/pipeline.py`), those of the pipeline's methods included. Both pass
the recipe's `reconstruct` (the CLI's own `--reconstruct` wins when given); they differ in guidance:
the CLI passes one `--guidance-scale`, the callback loops over `validation.guidance_scales`.

A checkpoint carries the recipe it was trained with (`src/poseydon/training/recipe.py`).
Sampling loads its config from `configs/sample.yaml`, and the recipe turns a
`features:` mismatch into an error instead of output with the right shapes and the wrong
meaning. Both sides are filled with the schema's defaults before they are compared, so a
key an older recipe never recorded compares as its default, today's default and not the
one in force when it trained. A recorded block that no longer decodes (an argument since
removed, a block without its `type:`) is reported as a mismatch.
The recipe also holds the `prepare` chain and the contact thresholds, which `check_recipe`
does not compare. `MotionPipeline.from_checkpoint` (`src/poseydon/pipeline.py`) builds from the recipe alone.
`MotionPipeline.from_config` builds from the config, and refuses a checkpoint whose recipe disagrees.
`poseydon sample` and `poseydon retarget` still do not compare the `prepare` chain.

The training callback samples with DDPM. A retarget has no transition zone to anchor, so the inversion of DDIM gains
nothing. The sampler is still an argument, because the choice is the caller's.

The callback logs seven scalars for each pair and guidance scale (`src/poseydon/training/metrics.py`). Six are in units
of the rig's mean bone length, so a scorpion and a flamingo share one axis. The seventh, `root_trajectory_error`, is in
the units the two rigs were authored in.

| Scalar | What it measures |
|---|---|
| `foot_skate` | the horizontal move of a foot while its contact flag is set, on the solved positions |
| `bone_length_drift` | the distance of a joint to its parent against its bone length, on the raw predicted positions |
| `ik_residual_mean`, `ik_residual_max` | the distance between the predicted and the solved positions |
| `root_trajectory_error` | the root's XZ velocity against the content clip's, each divided by its rig's `scale_factor` |
| `rec_error` | the content decoded onto its own rig, against the content |
| `rec_cycle_error` | the retarget decoded back onto the content's rig, against the content |

Drift and residual separate two faults. A large drift says that the model predicts bad bone lengths. A large residual
says that the solver had to move joints a long way.
