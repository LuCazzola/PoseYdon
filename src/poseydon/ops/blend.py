"""Blending: interpolate between two motions in the semantic latent."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from poseydon.core.batch import Cond, Masks
from poseydon.models.base import Denoiser
from poseydon.ops.base import OPERATIONS, Operation
from poseydon.process.base import Process
from poseydon.sampling.base import Control, Sampler
from poseydon.sampling.controls.latent_mix import LatentMix, build_schedule


@OPERATIONS.register("blend")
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
    ) -> torch.Tensor:
        if getattr(model, "encode", None) is None:
            raise TypeError(
                f"{type(model).__name__} has no `encode`, so there is no semantic latent "
                "to blend: the mixed latent would be ignored and the sample unblended."
            )
        return super().run(model, process, sampler, shape, cond, device, generator, masks)
