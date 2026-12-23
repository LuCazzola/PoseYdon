"""A trained model to motion in Python, in memory.

A `MotionPipeline` is built from a checkpoint alone, whose recipe names the features, the model, the process, the
conditioning and how a character is prepared, or from a decoded config, as the commands do. It reads no config file and
writes no file. `run_operation` is the one place of the library that samples.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import draccus
import numpy as np
import torch

from poseydon.api import _checkpoint_recipe, _load_weights
from poseydon.build.prepare import PREPARE
from poseydon.conditioners.base import CONDITIONERS, Conditioner
from poseydon.conditioners.skeleton import JointNames
from poseydon.config import Contact, FeaturesConfig, SampleConfig
from poseydon.core.animation import Animation, RigidBodyAnimation
from poseydon.core.batch import Cond, Masks, MotionBatch, WindowInfo
from poseydon.core.registry import entry_of
from poseydon.core.skeleton import resolve
from poseydon.data.dataset import ClipView
from poseydon.data.normalize import Normalizer
from poseydon.features.base import FEATURES
from poseydon.features.reconstruct import RECONSTRUCTORS, Reconstructor
from poseydon.features.reduce import DEFAULT_RULES, REDUCE
from poseydon.models.base import CLEAN_MOTION, MODELS, Denoiser
from poseydon.ops.base import Operation
from poseydon.ops.blend import BlendClips
from poseydon.ops.generate import Generate
from poseydon.ops.inbetween import Inbetween
from poseydon.ops.retarget import Retarget
from poseydon.process.base import PROCESSES, Process
from poseydon.process.flow import FlowMatching
from poseydon.rig import DEFAULT_CONTACT, PreparedClip, Rig
from poseydon.sampling.base import SAMPLERS, Control, Sampler
from poseydon.sampling.diffusion import DDIM
from poseydon.sampling.flow import Euler
from poseydon.training.recipe import ABSENT, DEFAULT_RECONSTRUCT, _select, reconstruct_of, recipe_from_checkpoint

__all__ = ["MotionPipeline", "Sampled", "Subject", "run_operation"]

# Why a model that needs a clip's own latent cannot `generate`; `poseydon.api.judge_checkpoint` says it too.
NEEDS_A_CLIP = "generate: it denoises around a clip's own latent, and `generate` gives it no clip"


@dataclass(kw_only=True)
class _Recipe:
    """The part of a checkpoint's recipe a pipeline is built from, decoded by the schemas that wrote it."""

    features: FeaturesConfig
    model: MODELS.Config
    process: PROCESSES.Config
    conditioners: list[CONDITIONERS.Config] = field(default_factory=list)
    prepare: list[PREPARE.Config] | None = None
    reduce: list[REDUCE.Config] | None = None
    contact: Contact | None = None


def _decode(recorded: Mapping, path: str | Path) -> _Recipe:
    where = {"features": "features", "model": "model", "process": "process", "conditioners": "conditioners",
             "prepare": "data.prepare", "reduce": "data.reduce", "contact": "data.labels.contact"}
    tree = {key: _select(recorded, dotted, ABSENT) for key, dotted in where.items()}
    tree = {key: value for key, value in tree.items() if value is not ABSENT}
    tree.setdefault("contact", DEFAULT_CONTACT)
    try:
        return draccus.decode(_Recipe, tree)
    except Exception as error:
        raise ValueError(
            f"{path}: its recipe does not decode ({error}). If it names a component of your own, import the module "
            "that registers it first; if not, the checkpoint is older than today's schemas: train it again"
        ) from error


def _full_chain(entries: Iterable) -> list[dict]:
    """A ``prepare:`` list with every argument of every stage filled in, so two chains compare."""
    entries = [dict(e) if isinstance(e, Mapping) else e for e in entries]
    return [entry_of(stage) for stage in draccus.decode(list[PREPARE.Config], entries)]


def _width(blocks: Sequence[str]) -> int:
    """The feature width of ``blocks``: a model's input size."""
    return sum(FEATURES.get(name).width for name in blocks)


def _tile(value, times: int):
    """Repeat one skeleton's conditioning across a batch of samples."""
    if isinstance(value, dict):
        return {k: _tile(v, times) for k, v in value.items()}
    return value[:1].repeat(times, *([1] * (value.ndim - 1)))


@dataclass(frozen=True)
class Subject:
    """The character a clip is sampled on, as the model reads it."""

    #: The reduced skeleton; the result takes its ``fps``.
    template: RigidBodyAnimation
    #: Its ``spec`` is the feature spec.
    normalizer: Normalizer
    #: A batch of ONE.
    cond: Cond


@dataclass(frozen=True)
class Sampled:
    """One sample, before anyone decides what to write.

    ``positions`` and ``anim`` are lazy because `positions_ik` solves once for each: `poseydon.api.sample` needs both,
    and a retarget needs only ``anim``.
    """

    #: Denormalized float64 ``(F, J, D)``.
    features: np.ndarray
    subject: Subject
    reconstructor: Reconstructor

    @cached_property
    def positions(self) -> np.ndarray:
        """``(F, J, 3)`` global joint positions."""
        return self.reconstructor.positions(self.features, self.subject.normalizer.spec, self.subject.template)

    @cached_property
    def anim(self) -> RigidBodyAnimation | None:
        """The motion, or None when the reconstruction yields no rotations."""
        if not self.reconstructor.produces_rotations:
            return None
        return self.reconstructor.anim(self.features, self.subject.normalizer.spec, self.subject.template)


def run_operation(
    operation: Operation,
    subject: Subject,
    *,
    model: Denoiser,
    process: Process,
    sampler: Sampler,
    reconstruct: str | Mapping | RECONSTRUCTORS.Config,
    frames: int,
    samples: int = 1,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    controls: Sequence[Control] = (),
) -> list[Sampled]:
    """``samples`` samples of ``operation`` on ``subject``, each ``frames`` frames long.

    The one place that samples. ``model`` is on ``device`` already. It seeds nothing: `MotionPipeline.run` does.
    ``controls`` are the caller's own, and run at each step after the operation's.
    """
    reconstructor = RECONSTRUCTORS.build(reconstruct)
    # One sample takes the conditioning as it is: a user's conditioner may give a payload `_tile` cannot repeat.
    cond = subject.cond if samples == 1 else Cond({k: _tile(v, samples) for k, v in subject.cond.payloads.items()})
    joints = len(subject.template.names)
    masks = Masks(
        frames=torch.ones(samples, frames, dtype=torch.bool), joints=torch.ones(samples, joints, dtype=torch.bool),
    )
    with torch.no_grad():
        out = operation.run(
            model=model, process=process, sampler=sampler,
            shape=(samples, joints, subject.normalizer.spec.dim, frames), cond=cond.to(device), device=device,
            generator=generator, masks=masks.to(device), controls=controls,
        )
    return [
        Sampled(
            features=subject.normalizer.denormalize(out[i].permute(2, 0, 1).cpu().numpy().astype("float64")),
            subject=subject, reconstructor=reconstructor,
        )
        for i in range(samples)
    ]


class MotionPipeline:
    """A trained model with what turns its output into motion.

    ``model``, ``process`` and ``sampler`` are plain attributes: put in an object of your own, a subclass of
    `Denoiser`, `Process` or `Sampler`, with no registration. The model must be in ``eval()`` mode. ``conditioners``
    is a list of `Conditioner` objects, and ``reconstruct`` is a registered name or its config. `generate`,
    `inbetween`, `blend` and `retarget` take ``controls``: your own `Control` objects, which run at each step after the
    ones the method uses itself. A loss of your own goes into a `MotionTask`.
    ``blocks`` and ``prepare`` say what a `Rig` must be made with, and `rig` makes one that way.
    """

    model: Denoiser
    process: Process
    sampler: Sampler
    conditioners: list[Conditioner]
    reconstruct: str | Mapping | RECONSTRUCTORS.Config
    blocks: tuple[str, ...]
    prepare: tuple[dict, ...]

    def __init__(
        self,
        *,
        recipe: _Recipe,
        model: Denoiser,
        process: Process,
        sampler: Sampler,
        conditioners: list[Conditioner],
        reconstruct: str | Mapping | RECONSTRUCTORS.Config,
        prepare: Sequence[dict],
    ) -> None:
        self._recipe = recipe
        self.model = model
        self.process = process
        self.sampler = sampler
        self.conditioners = conditioners
        self.reconstruct = reconstruct
        self.prepare = tuple(prepare)
        self.blocks = tuple(recipe.features.blocks)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, *, prepare: Sequence | None = None, joint_names: str | Path | None = None,
    ) -> MotionPipeline:
        """The pipeline of one trained checkpoint.

        ``prepare`` is the chain of a checkpoint trained before chains were recorded, as `Rig.from_files` takes it.
        ``joint_names`` is the ``.npz`` of joint-name embeddings, for a checkpoint trained with them.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        recorded = recipe_from_checkpoint(state, path)
        if recorded is None:
            raise ValueError(f"{path}: the checkpoint carries no recipe and none sits beside it")
        recipe = _decode(recorded, path)

        given = None if prepare is None else _full_chain(prepare)
        chain = None if recipe.prepare is None else [entry_of(stage) for stage in recipe.prepare]
        if chain is None and given is None:
            raise ValueError(
                f"{path}: the checkpoint records no `prepare` chain (it was trained before chains were recorded): "
                "pass the chain of its corpus as `prepare=` to `from_checkpoint`"
            )
        if chain is not None and given is not None and chain != given:
            raise ValueError(f"{path}: the checkpoint records another chain than `prepare=`: {chain}, not {given}")

        model = recipe.model.build(feature_dim=_width(recipe.features.blocks)).eval()
        _load_weights(model, state)
        process = recipe.process.build()
        conditioners = [c.build() for c in recipe.conditioners]
        if joint_names is not None:
            if not any(isinstance(c, JointNames) for c in conditioners):
                raise ValueError(f"{path}: the checkpoint was not trained with joint names, so it takes no `joint_names=`")
            conditioners = [JointNames(cache=joint_names) if isinstance(c, JointNames) else c for c in conditioners]
        # 100 DDIM steps is what `poseydon sample` takes by default.
        sampler = Euler() if isinstance(process, FlowMatching) else DDIM(steps=min(100, process.num_steps))
        return cls(
            recipe=recipe, model=model, process=process, sampler=sampler, conditioners=conditioners,
            reconstruct=reconstruct_of(None, recorded), prepare=given if chain is None else chain,
        )

    @classmethod
    def from_config(
        cls, config: SampleConfig, checkpoint: str | Path | None = None, *, sampler: str | Mapping | None = None,
    ) -> MotionPipeline:
        """The pipeline of a decoded config: what `poseydon sample` and `poseydon retarget` call.

        With no ``checkpoint`` the model is untrained, its weights drawn from ``config.seed``. A checkpoint must agree
        with the config: `ValueError` when its recorded recipe does not. ``sampler`` is a registered name or entry that
        replaces ``config.sampler``. ``prepare`` is the chain the checkpoint records, else the config's.
        """
        # First: a `features:` that disagrees with the checkpoint's would otherwise sample silent garbage.
        state, recorded = _checkpoint_recipe(config, checkpoint)
        recipe = _Recipe(
            features=config.features, model=config.model, process=config.process, conditioners=config.conditioners,
            prepare=config.data.prepare, reduce=config.data.reduce, contact=config.data.labels.contact,
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config.seed)
            model = recipe.model.build(feature_dim=_width(config.features.blocks)).eval()
        if state is not None:
            _load_weights(model, state)
        if config.reconstruct is None and recorded is not None and "reconstruct" not in recorded:
            print(
                f"{checkpoint}'s recipe records no reconstruction; "
                f"falling back to `{DEFAULT_RECONSTRUCT}`",
                file=sys.stderr,
            )
        # Not decoded: the commands never compare the chain, so one that no longer decodes must not stop them.
        chain = _select(recorded or {}, "data.prepare")
        if chain is None:
            chain = recipe.prepare
        return cls(
            recipe=recipe, model=model, process=recipe.process.build(),
            sampler=SAMPLERS.build(config.sampler if sampler is None else sampler),
            conditioners=[c.build() for c in recipe.conditioners],
            reconstruct=reconstruct_of(config.reconstruct, recorded), prepare=[entry_of(stage) for stage in chain],
        )

    @property
    def device(self) -> torch.device:
        """Where the model's parameters are; the CPU for a model with none."""
        first = next(self.model.parameters(), None)
        return torch.device("cpu") if first is None else first.device

    def rig(self, rest: str | Path | Animation, clips: Iterable[str | Path | Animation], manifest: str | Path) -> Rig:
        """A `Rig` from a character's files (`Rig.from_files`), prepared as the checkpoint's corpus was.

        A chain with a stage that reads the skin (`prune_unskinned`) needs a prepared corpus, so such a character
        comes from `Rig.load`. A chain that grounds on the mesh falls back to the lowest joint, with a warning.
        """
        recipe = self._recipe
        return Rig.from_files(
            rest, clips, manifest, blocks=self.blocks, prepare=self.prepare, reduce=self._rules(DEFAULT_RULES),
            normalize=recipe.features.normalize,
            contact=None if recipe.contact is None else dataclasses.asdict(recipe.contact),
        )

    def generate(
        self, rig: Rig, *, frames: int = 40, seed: int = 0, controls: Sequence[Control] = (),
    ) -> RigidBodyAnimation:
        """``frames`` frames of new motion for ``rig``; the same ``seed`` gives the same clip.

        The clip stands on the joints the model sees, in the standard form, starting at the origin, as `Rig.recover`
        gives it and as `poseydon sample` writes it; `Rig.restore` brings it onto the source rig. It writes no file.
        A rig from `Rig.load` keeps the ``contact`` given there.
        """
        if frames < 1:
            raise ValueError(f"frames must be at least 1, not {frames}")
        self._refuse_autoencoder(NEEDS_A_CLIP)
        self._check(rig)
        return self._run(Generate(), rig, frames, seed, controls=controls)

    def inbetween(
        self, rig: Rig, clip: PreparedClip, *, head: int, tail: int, seed: int = 0, keep_last: bool = True,
        controls: Sequence[Control] = (),
    ) -> RigidBodyAnimation:
        """``clip``, a prepared clip of ``rig``, with its first ``head`` and last ``tail`` frames held and the rest new.

        The result is as `generate` gives it: the joints the model sees, in the standard form, starting at the origin;
        `Rig.restore` brings it back. It writes no file. The held frames keep the clip's poses, facing and height:
        exactly with ``pipe.reconstruct = "fk"``, and within a few hundredths of the character's size with
        `positions_ik`, which refits every frame and which checkpoints record by default. The ground path of the tail
        follows from the generated middle, because features hold steps, not places.

        ``keep_last``: features cost the last frame. True holds the last pose for one more frame, so the result has the
        clip's own frame count; False gives one frame less, and is what `poseydon sample` does.
        """
        self._refuse_autoencoder(
            "in-between: it denoises around a clip's own latent, and `inbetween` only holds frames of its clip")
        batch = self._batch(rig, clip, keep_last)
        operation = Inbetween.from_endpoints(batch.x, self.process, head, tail)
        return self._run(operation, rig, batch.n_frames, seed, fps=clip.anim.fps, controls=controls)

    def blend(
        self, rig: Rig, reference: PreparedClip, target: PreparedClip, *, reference_rig: Rig | None = None,
        target_rig: Rig | None = None, schedule: str = "ease", seed: int = 0, keep_last: bool = True,
        controls: Sequence[Control] = (),
    ) -> RigidBodyAnimation:
        """``reference`` cross-faded into ``target``, sampled on ``rig``, by a model with an encoder (`modiffae`).

        A clip of another rig than ``rig`` needs ``reference_rig`` or ``target_rig``. A longer clip is cut at its end to
        the shorter one's length. The result runs at the reference's frame rate. It stands on the joints the model
        sees, in the standard form, starting at the origin; `Rig.restore` brings it back. It writes no file.

        ``keep_last``: features cost the last frame. True holds the last pose for one more frame, so the result has the
        shorter clip's frame count; False gives one frame less, and is what `poseydon sample` does.
        """
        self._check(rig)
        batches = {
            "reference": self._batch(reference_rig or rig, reference, keep_last),
            "target": self._batch(target_rig or rig, target, keep_last),
        }
        operation = BlendClips("reference", "target", schedule=schedule)
        operation.bind(batches.__getitem__)
        frames = min(batch.n_frames for batch in batches.values())
        return self._run(operation, rig, frames, seed, fps=reference.anim.fps, controls=controls)

    def retarget(
        self, rig: Rig, content: PreparedClip, content_rig: Rig, *, seed: int = 0, keep_last: bool = True,
        controls: Sequence[Control] = (),
    ) -> RigidBodyAnimation:
        """The motion of ``content``, a prepared clip of ``content_rig``, on ``rig``, by a model with an encoder.

        The result stands on the joints the model sees, in the standard form, starting at the origin; `Rig.restore`
        brings it back. It writes no file. `poseydon retarget` samples with `DDPM`: set ``pipe.sampler = DDPM()`` for
        its clip (gaussian diffusion only, as the command).

        ``keep_last``: features cost the last frame. True holds the last pose for one more frame, so the result has the
        clip's own frame count; False gives one frame less, and is what `poseydon retarget` does.
        """
        self._check(rig)
        batch = self._batch(content_rig, content, keep_last)
        # `poseydon retarget` draws its noise from a generator of its own.
        generator = torch.Generator(device=self.device).manual_seed(seed)
        return self._run(Retarget(batch.x, batch.cond), rig, batch.n_frames, seed, fps=content.anim.fps,
                         generator=generator, controls=controls)

    def run(
        self, operation: Operation, subject: Subject, *, frames: int, samples: int = 1, seed: int = 0,
        generator: torch.Generator | None = None, controls: Sequence[Control] = (),
    ) -> list[Sampled]:
        """``samples`` samples of any `Operation` on ``subject``, one built from a config included; the same ``seed``
        gives the same samples, and torch's random state is left as it was.

        It does not check how the subject was prepared: `generate`, `inbetween`, `blend` and `retarget` are the checked
        calls for a `Rig`. The conditioning comes from the subject, so ``pipe.conditioners`` has no effect here.
        ``generator`` draws the sampler's noise in place of the seeded default one. ``controls`` run at each step after
        the operation's own.
        """
        device = self.device
        cuda = device.type == "cuda"
        with torch.random.fork_rng(devices=[device] if cuda else []):
            torch.default_generator.manual_seed(seed)
            if cuda:
                # A control such as `Inbetween` draws from the device's default generator.
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            # `poseydon sample` draws a model's initial weights before its noise: draw them too, for the same clip.
            self._recipe.model.build(feature_dim=_width(self.blocks))
            return run_operation(
                operation, subject, model=self.model, process=self.process, sampler=self.sampler,
                reconstruct=self.reconstruct, frames=frames, samples=samples, device=device, generator=generator,
                controls=controls,
            )

    def _refuse_autoencoder(self, cannot: str) -> None:
        """Refuse a model that needs a clip's own latent; ``cannot`` ends the sentence that says why."""
        if CLEAN_MOTION in getattr(self.model, "requires", ()):
            raise ValueError(f"{type(self.model).__name__} cannot {cannot}")

    def _cond(self, rig: Rig) -> Cond:
        """What tells the model which character it moves."""
        view = ClipView(
            record=None, anim=rig.template, resolved=resolve(rig.manifest, rig.template.names),
            normalizer=rig.normalizer, rest_frame=rig.rest_frame(), clip="rest", rig=rig.record.rig,
            root=rig.record.corpus,
        )
        joints = len(rig.template.names)
        return Cond({c.name: c.collate([c.extract(view)], joints) for c in self.conditioners})

    def _batch(self, rig: Rig, clip: PreparedClip, keep_last: bool) -> MotionBatch:
        """``clip`` as the model reads it: a batch of one, on ``rig``."""
        self._check(rig, clip)
        features = rig.features(clip, keep_last=keep_last)
        if not len(features):
            raise ValueError(f"{rig.record.rig}: a clip of one frame has no feature frame: it needs `keep_last=True`")
        # C-contiguous: `randn_like` fills a transposed layout in another order, so the noise would not be the command's.
        x = torch.from_numpy(np.ascontiguousarray(features.transpose(1, 2, 0), dtype=np.float32)[None])
        frames, joints = x.shape[-1], x.shape[1]
        return MotionBatch(
            x=x, spec=rig.normalizer.spec,
            masks=Masks(frames=torch.ones(1, frames, dtype=torch.bool), joints=torch.ones(1, joints, dtype=torch.bool)),
            window=WindowInfo(start=torch.zeros(1, dtype=torch.long), source_length=torch.tensor([frames])),
            cond=self._cond(rig),
        )

    def _run(
        self, operation: Operation, rig: Rig, frames: int, seed: int, *, fps: float | None = None,
        generator: torch.Generator | None = None, controls: Sequence[Control] = (),
    ) -> RigidBodyAnimation:
        """``frames`` frames of ``operation`` sampled on ``rig``, back as motion at ``fps``."""
        reconstructor = RECONSTRUCTORS.build(self.reconstruct)
        if not reconstructor.produces_rotations:
            raise ValueError(f"`{reconstructor.name}` yields no rotations, so no clip: use `fk` or `positions_ik`")

        cond = self._cond(rig)
        # No conditioner gives CLEAN_MOTION: `_refuse_autoencoder` judges it, and `blend` and `retarget` do without it.
        self.model.check_conditioners(set(cond.payloads) | {CLEAN_MOTION})
        template = rig.template if fps is None else dataclasses.replace(rig.template, fps=fps)
        subject = Subject(template=template, normalizer=rig.normalizer, cond=cond)
        return self.run(
            operation, subject, frames=frames, seed=seed, generator=generator, controls=controls,
        )[0].anim

    def _rules(self, otherwise: Sequence = ()) -> Sequence:
        """The reduce rules the recipe holds, else ``otherwise``."""
        return otherwise if self._recipe.reduce is None else REDUCE.build_all(self._recipe.reduce)

    def _check(self, rig: Rig, clip: PreparedClip | None = None) -> None:
        """Refuse a rig, or a clip, prepared another way than the checkpoint's corpus: its features would mean
        something else."""
        differs = []
        if tuple(rig.blocks) != self.blocks:
            differs.append(("features", tuple(rig.blocks), self.blocks))
        chain = _full_chain(rig.record.chain.entries)
        if chain != list(self.prepare):
            differs.append(("prepare", chain, list(self.prepare)))
        if self._recipe.reduce is not None and tuple(rig.record.reduction_rules) != tuple(self._rules()):
            differs.append(("reduce", tuple(rig.record.reduction_rules), tuple(self._rules())))
        if differs:
            lines = "".join(f"\n  `{what}` differs:\n    the rig: {has}\n    the checkpoint: {wants}"
                            for what, has, wants in differs)
            raise ValueError(
                f"{rig.record.rig}: this rig was not made as the checkpoint's corpus was:{lines}\n"
                "Make the rig with `pipe.rig(...)`, or load it from a corpus prepared with the checkpoint's chain."
            )
        if clip is None or clip.chain is None:
            return
        chain = _full_chain(clip.chain.entries)
        if chain != list(self.prepare):
            raise ValueError(
                f"{rig.record.rig}: the clip was prepared by another chain than the checkpoint's corpus:\n"
                f"  `prepare` differs:\n    the clip: {chain}\n    the checkpoint: {list(self.prepare)}\n"
                "Prepare the clip with the rig given beside it: `rig.prepare(...)`."
            )
