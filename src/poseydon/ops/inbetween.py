"""In-betweening: generate the middle, keep the ends."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from poseydon.core.batch import Cond, Masks, MotionBatch
from poseydon.models.base import CLEAN_MOTION, TEMPORAL_VALID, Denoiser
from poseydon.ops.base import OPERATIONS, Operation, first_frames, semantic_latent
from poseydon.process.base import Process
from poseydon.process.gaussian import GaussianDiffusion
from poseydon.sampling.base import Control, Sampler
from poseydon.sampling.controls.inbetween import Inbetween as InbetweenControl
from poseydon.sampling.controls.latent_pin import LatentPin


class Inbetween(Operation):
    """Fill a gap between known frames.

    Nothing about the model changes: the known frames are imputed at every
    sampling step, so any denoiser trained for synthesis can do this. A model that
    denoises around a clip's own latent gets the latent of the held frames, pinned
    at each step.
    """

    def __init__(
        self, reference: torch.Tensor, known: torch.Tensor, process: GaussianDiffusion
    ) -> None:
        self.reference = reference
        self.known = known
        self.process = process
        self._latent: torch.Tensor | None = None

    @classmethod
    def from_endpoints(
        cls,
        reference: torch.Tensor,
        process: GaussianDiffusion,
        head: int,
        tail: int,
    ) -> Inbetween:
        """Keep the first ``head`` and last ``tail`` frames, generate the rest."""
        if head < 0 or tail < 0:
            raise ValueError(f"`head` and `tail` count frames, so neither is negative: got {head} and {tail}")
        n_frames = reference.shape[-1]
        if head + tail >= n_frames:
            raise ValueError(
                f"keeping {head} + {tail} frames leaves nothing to generate in "
                f"a {n_frames}-frame window"
            )
        known = torch.zeros(reference.shape[0], n_frames, dtype=torch.bool)
        known[:, :head] = True
        known[:, n_frames - tail :] = True
        return cls(reference=reference, known=known, process=process)

    def build_controls(self, cond: Cond) -> Sequence[Control]:
        hold = InbetweenControl(reference=self.reference, known=self.known, process=self.process)
        return [hold] if self._latent is None else [hold, LatentPin(self._latent)]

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
        self._latent = None
        if CLEAN_MOTION in getattr(model, "requires", ()):
            if getattr(model, "encode", None) is None:
                raise TypeError(
                    f"{type(model).__name__} has no `encode`, so there is no semantic "
                    "latent of the held frames. Sampling anyway would produce an in-between "
                    "from a model that lacks the clip latent it denoises around."
                )
            self._latent = self._held_latent(model, cond, device, masks)
        return super().run(model, process, sampler, shape, cond, device, generator, masks, controls)

    def _held_latent(
        self, model: Denoiser, cond: Cond, device: torch.device | str, masks: Masks | None
    ) -> torch.Tensor:
        """The latent of the held frames alone: with the whole clip in it, the model would copy the middle."""
        known = self.known.to(device)
        batch, frames = known.shape
        # Row by column, index 0 the rest frame: each frame reads the rest frame and the held ones, the rest frame itself alone.
        visible = torch.cat([known.new_ones(batch, 1), known], dim=1)[:, None].repeat(1, frames + 1, 1)
        visible[:, 0, 1:] = False
        # The mask hides a frame from the others; its own latent still reads its features, so those go to 0 too.
        held = self.reference.to(device) * known[:, None, None]
        return semantic_latent(model, held, Cond({**cond.to(device).payloads, TEMPORAL_VALID: visible}), masks)


@OPERATIONS.register("inbetween")
class InbetweenClip(Operation):
    """`Inbetween` as a config names it: the first ``head`` and last ``tail`` frames of ``clip``, ``<rig>/<action>``,
    held on the clip's own rig and the rest generated."""

    def __init__(self, clip: str, head: int, tail: int) -> None:
        self.clip, self.head, self.tail = clip, head, tail
        self.rig = clip.partition("/")[0]
        self._loaded: MotionBatch | None = None

    def bind(self, load: Callable[[str], MotionBatch]) -> None:
        self._loaded = load(self.clip)

    def build_controls(self, cond: Cond) -> Sequence[Control]:
        raise RuntimeError("`run` builds the `Inbetween` that holds the clip")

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
        reference, _ = first_frames(self._loaded, self.clip, shape[-1])
        if tuple(reference.shape) != tuple(shape):
            raise ValueError(f"`{self.clip}` is {tuple(reference.shape)} and the sample {tuple(shape)}")
        operation = Inbetween.from_endpoints(reference, process, self.head, self.tail)
        return operation.run(model, process, sampler, shape, cond, device, generator, masks, controls)
