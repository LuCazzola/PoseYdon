"""Blending: interpolate between two motions in the semantic latent."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch

from poseydon.core.batch import Cond, Masks, MotionBatch
from poseydon.models.base import Denoiser
from poseydon.ops.base import OPERATIONS, Operation, first_frames, semantic_latent
from poseydon.process.base import Process
from poseydon.sampling.base import Control, Sampler
from poseydon.sampling.controls.latent_mix import LatentMix, build_schedule


def _refuse_no_encoder(model: Denoiser) -> None:
    if getattr(model, "encode", None) is None:
        raise TypeError(
            f"{type(model).__name__} has no `encode`, so there is no semantic latent "
            "to blend: the mixed latent would be ignored and the sample unblended."
        )


class Blend(Operation):
    """Cross-fade two clips through a latent model's semantic space."""

    def __init__(
        self,
        reference: torch.Tensor,
        target: torch.Tensor,
        schedule: str = "ease",
        frame_dim: int = 0,
        **schedule_kwargs: object,
    ) -> None:
        """``frame_dim`` is the latents' frame axis, the one the schedule runs along (see `LatentMix`)."""
        if reference.shape != target.shape:
            raise ValueError(
                f"reference {tuple(reference.shape)} and target {tuple(target.shape)} "
                "must have the same shape to be blended"
            )
        self.reference = reference
        self.target = target
        self.frame_dim = frame_dim
        self.alpha: np.ndarray = build_schedule(schedule, reference.shape[frame_dim], **schedule_kwargs)

    def build_controls(self, cond: Cond) -> Sequence[Control]:
        return [LatentMix(self.reference, self.target, self.alpha, frame_dim=self.frame_dim)]

    def run(
        self,
        model: Denoiser,
        process: Process,
        sampler: Sampler,
        shape: tuple[int, ...],
        cond: Cond,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        masks: Masks | None = None,
        controls: Sequence[Control] = (),
    ) -> torch.Tensor:
        _refuse_no_encoder(model)
        return super().run(model, process, sampler, shape, cond, device, generator, masks, controls)


@OPERATIONS.register("blend")
class BlendClips(Operation):
    """`Blend` as a config names it: clip ``reference`` cross-faded into clip ``target``, each ``<rig>/<action>``.

    The model sampling them encodes both, so the clips may be of any rig, the sampled one included.
    """

    def __init__(self, reference: str, target: str, schedule: str = "ease", frame_dim: int = 0) -> None:
        self.reference, self.target, self.schedule, self.frame_dim = reference, target, schedule, frame_dim
        self._loaded: dict[str, MotionBatch] = {}

    def bind(self, load: Callable[[str], MotionBatch]) -> None:
        self._loaded = {name: load(name) for name in (self.reference, self.target)}

    def build_controls(self, cond: Cond) -> Sequence[Control]:
        raise RuntimeError("`run` builds the `Blend` that holds the encoded clips")

    def run(
        self,
        model: Denoiser,
        process: Process,
        sampler: Sampler,
        shape: tuple[int, ...],
        cond: Cond,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        masks: Masks | None = None,
        controls: Sequence[Control] = (),
    ) -> torch.Tensor:
        _refuse_no_encoder(model)
        latents = []
        for name in (self.reference, self.target):
            x, clip_masks = first_frames(self._loaded.get(name), name, shape[-1])
            latent = semantic_latent(model, x.to(device), self._loaded[name].cond.to(device), clip_masks.to(device))
            latents.append(latent)
        operation = Blend(*latents, schedule=self.schedule, frame_dim=self.frame_dim)
        return operation.run(model, process, sampler, shape, cond, device, generator, masks, controls)
