"""Operations: the user-facing verbs.

An operation assembles inputs, picks the controls that express what is being
done, and runs a sampler. Adding a motion task is usually a Control plus a thin
Operation, not a new sampling loop.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import torch

from poseydon.core.batch import Cond, Masks, MotionBatch
from poseydon.core.registry import Registry
from poseydon.models.base import Denoiser
from poseydon.process.base import Process
from poseydon.sampling.base import Control, Sampler


class Operation(ABC):
    """What to do with a trained model."""

    @abstractmethod
    def build_controls(self, cond: Cond) -> Sequence[Control]:
        """The controls that express this operation."""

    #: The rig the operation's clips fix the sample to, or None to leave it to the caller.
    rig: str | None = None

    def bind(self, load: Callable[[str], MotionBatch]) -> None:
        """Take the clips a config names as ``<rig>/<action>``; ``load`` gives each at full length, one row per sample.

        `poseydon.api.sample` calls it before `run`. An operation built from tensors names no clip and needs nothing.
        """
        return None

    #: Classifier-free guidance strength, `uncond + w * (cond - uncond)`: 0 unconditional, 1 the
    #: default identity (samples the model as trained), (0, 1) weakens, above 1 extrapolates. Declared
    #: here so `wrap_model` has ONE implementation: operations differ in what they condition on.
    guidance_scale: float = 1.0

    def wrap_model(self, model: Denoiser) -> Denoiser:
        """The denoiser this operation actually samples with.

        Identity at scale 1, which is every operation's default and the only
        scale that changes nothing: `uncond + 1 * (cond - uncond) == cond`.
        Guidance needs two forward passes per step, which a `Control` cannot do
        -- it is given the state and the conditioning, never the model -- so it
        wraps here instead.

        `!= 1.0`, not `> 1.0`: scales below 1 are meaningful too, and 0 asks
        for the unconditional branch on purpose. Gating on `> 1.0` would
        silently hand back the conditional for every one of them.
        """
        if self.guidance_scale != 1.0:
            from poseydon.sampling.guidance import GuidedDenoiser

            return GuidedDenoiser(model, scale=self.guidance_scale)
        return model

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
        """Sample. ``controls`` are the caller's own: at each step they run after the operation's."""
        return sampler.sample(
            model=self.wrap_model(model),
            process=process,
            shape=shape,
            cond=cond,
            controls=[*self.build_controls(cond), *controls],
            device=device,
            generator=generator,
            masks=masks,
        )


def first_frames(clip: MotionBatch | None, name: str, frames: int) -> tuple[torch.Tensor, Masks]:
    """The first ``frames`` of a clip `Operation.bind` loaded, and its masks; raises if it is shorter or unbound."""
    if clip is None:
        raise RuntimeError(f"`{name}` is not loaded: `bind` the operation before `run`")
    if clip.n_frames < frames:
        raise ValueError(f"`{name}` has {clip.n_frames} frames, fewer than the {frames} to sample")
    return clip.x[..., :frames], Masks(frames=clip.masks.frames[:, :frames], joints=clip.masks.joints)


def semantic_latent(model: Denoiser, x: torch.Tensor, cond: Cond, masks: Masks | None = None) -> torch.Tensor:
    """The clip's semantic latent from ``model.encode``; what `blend` and `retarget` need of a model.

    ``encode(x, cond)`` returns the latent as one tensor, as `LatentDenoiser` declares, or a tuple with that tensor
    first, as `MoDiffAE` does with its KL terms; anything else is a `TypeError`. The latent's first axis is the frames.
    A blend given another ``frame_dim`` reads that axis; `MotionPipeline.blend` has no such argument. An ``encode``
    with an argument named ``masks``, with a default, gets the clip's masks from a blend; a retarget passes none.

    ``forward`` gets a ``z_t`` in feature space, ``(B, J, D, T)``, and must read the latent at ``cond["z_sem"]``.
    ``decode`` is not called. A model that ignores ``z_sem`` ignores the input clips, and nothing here can detect that.
    """
    # The caller has already refused a model with no `encode`, each with its own message.
    encode = model.encode
    takes_masks = "masks" in inspect.signature(encode).parameters
    out = encode(x, cond, masks=masks) if masks is not None and takes_masks else encode(x, cond)
    latent = out[0] if isinstance(out, tuple) and out else out
    if not isinstance(latent, torch.Tensor):
        what = type(out).__name__
        if isinstance(out, tuple):
            what = f"a tuple that starts with {type(out[0]).__name__}" if out else "an empty tuple"
        raise TypeError(
            f"{type(model).__name__}.encode returned {what}: it must return the clip's latent as a tensor, "
            "or a tuple with that tensor first"
        )
    return latent


OPERATIONS: Registry[Operation] = Registry("operation")
