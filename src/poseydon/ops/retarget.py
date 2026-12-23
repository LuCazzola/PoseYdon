"""Retargeting: decode one clip's semantics onto another rig."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from poseydon.core.batch import Cond, Masks
from poseydon.models.base import Denoiser
from poseydon.ops.base import OPERATIONS, Operation, semantic_latent
from poseydon.process.base import Process
from poseydon.sampling.base import Control, Sampler
from poseydon.sampling.controls.latent_pin import LatentPin


@OPERATIONS.register("retarget")
class Retarget(Operation):
    """Carry one clip's motion onto a different skeleton.

    The semantic latent is pooled over joints, so it describes WHAT is being
    done without describing what is doing it. Encoding a 40-joint Flamingo and
    decoding on a 63-joint Scorpion is therefore shape-valid by construction;
    only the frame count has to match.
    """

    def __init__(
        self,
        content: torch.Tensor,
        content_cond: Cond,
        guidance_scale: float = 1.0,
    ) -> None:
        self.content = content
        self.content_cond = content_cond
        # Guidance pushes from "any motion on this rig" towards "THIS content on this rig": the
        # unconditional branch swaps the pinned latent for the learned null, so it needs a checkpoint
        # trained with `model.cond_drop > 0` (otherwise the model raises).
        self.guidance_scale = guidance_scale
        self._latent: torch.Tensor | None = None

    def build_controls(self, cond: Cond) -> Sequence[Control]:
        if self._latent is None:
            raise RuntimeError("`run` encodes the content before building controls")
        return [LatentPin(self._latent)]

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
        if getattr(model, "encode", None) is None:
            raise TypeError(
                f"{type(model).__name__} has no `encode`, so there is no semantic "
                "latent to retarget. Sampling anyway would produce unconditional "
                "motion that looks like a retarget while ignoring the content clip."
            )

        # ONCE, before the trajectory: the content does not change as the target is denoised. BOTH
        # move to `device`: `Cond` carries tensors, and a CUDA clip against CPU conditioning faults in
        # the model; the tests' stub ignores `cond`, so only a real GPU run shows it.
        self._latent = semantic_latent(model, self.content.to(device), self.content_cond.to(device))
        return super().run(
            model, process, sampler, shape, cond, device, generator, masks, controls
        )
