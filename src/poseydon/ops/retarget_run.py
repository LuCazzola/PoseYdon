"""Running a retarget end to end, once, for everyone who needs one.

`poseydon retarget` and the training-time `RetargetValidation` callback do the
same thing and must keep doing the same thing: what is watched across a
three-day run has to be the code path that ships, or the run reports on
something nobody can reproduce afterwards. So the whole operation lives here as
one function, `write_retarget`, and both callers are thin: the command passes it
`MotionPipeline.run`, training validation passes its loose parts through
`run_retarget`, and both end in `poseydon.pipeline.run_operation`.

What it fixes, and why:

* **DDPM**, not DDIM -- retargeting has no transition zone to anchor, so DDIM
  inversion buys nothing. The sampler is an argument all the same, because the
  choice belongs to the caller's config, not to this module.
* **The content clip's own length.** Not a configured `n_frames`, and not the
  training window: the latent is per-frame, so the decode is exactly as long as
  what was encoded.
* **The recipe's reconstruction**: callers resolve it with
  `training.recipe.reconstruct_of` (their own `reconstruct:` first, then the
  recipe's), so `sample`, `retarget` and the callback cannot end up disagreeing
  about what a generated tensor means. None falls back to the same default.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from poseydon.build.index import ClipRecord
from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.registry import entry_of
from poseydon.data.collate import collate
from poseydon.data.dataset import ClipView, Item, MotionDataset
from poseydon.features import (
    RECONSTRUCTORS,
    contact_flags_from,
    extract_features,
    positions_from_features,
)
from poseydon.io.bvh import BVH
from poseydon.models.base import Denoiser
from poseydon.ops.retarget import Retarget

# `poseydon.pipeline` never imports this module at its top, or the two form a cycle.
from poseydon.pipeline import Sampled, Subject, run_operation
from poseydon.process.base import Process
from poseydon.sampling.base import Sampler
from poseydon.training import recipe

#: `<content_rig>_<action>__to__<target>`, for the human reading a validation directory of nine files.
#: `poseydon.api.judge` reads the target rig back from it.
SEPARATOR = "__to__"


@dataclass(frozen=True)
class RetargetResult:
    """One retarget: what was written, and what the metrics are measured on.

    `predicted_positions` and `solved_positions` are BOTH kept, and must stay
    that way. Bone-length drift is measured on the raw prediction, because on
    IK-solved output it is identically zero by construction -- that would
    measure the solver's parameterization rather than the model.
    """

    npz: Path
    #: the generated animation itself, lossless (`Animation.load`)
    anim: Path
    bvh: Path
    mp4: Path

    #: (F, J, 3) as the model predicted them
    predicted_positions: np.ndarray
    #: (F, J, 3) after reconstruction
    solved_positions: np.ndarray
    #: (F, 1, 1, C) the z_sem that was injected
    latent: torch.Tensor
    #: what was generated, on the target rig
    target_anim: RigidBodyAnimation
    #: the clip it was encoded from
    content_anim: RigidBodyAnimation
    #: the method actually used
    reconstruct: str

    @property
    def paths(self) -> tuple[Path, Path, Path, Path]:
        return self.npz, self.anim, self.bvh, self.mp4


def find_clip(dataset: MotionDataset, rig: str, action: str) -> ClipRecord:
    """The one indexed clip of `rig` performing `action`.

    Pairs are a QUERY -- same action, different skeleton -- not a materialized
    list of filenames, so both callers resolve them the same way.
    """
    matching = [
        record
        for record in dataset.records
        if record.skeleton == rig and record.action == action
    ]
    if not matching:
        raise LookupError(
            f"no clip `{rig}/{action}` in this dataset. `poseydon list` does not "
            "enumerate clips; check the index and the split."
        )
    return matching[0]


def find_clip_of_rig(dataset: MotionDataset, rig: str) -> ClipRecord:
    """The rig's rest clip, whose conditioning and geometry stand for the rig's.

    Every prepared clip of a rig shares its offsets (`FaceAxis` turns only the
    root), so this is a fixed choice rather than a correctness one: the rig's
    declared reference, the same clip `tpose` and `skeleton.npz` come from. A
    one-frame rest clip (an authored or FBX T-pose) is not in the index, so the
    rig's first indexed clip stands in; its rest frame is the rest clip's anyway
    (`MotionDataset._rest_frame_of`).
    """
    records = [record for record in dataset.records if record.skeleton == rig]
    if not records:
        raise LookupError(f"no clips for skeleton `{rig}` in this dataset")
    rest = dataset.rest_action(rig)
    return next((record for record in records if record.action == rest), records[0])


def _resolve(dataset: MotionDataset, content: ClipRecord | str) -> ClipRecord:
    if isinstance(content, ClipRecord):
        return content
    rig, _, action = str(content).partition("/")
    if not action:
        raise ValueError(f"expected `<rig>/<action>`, got `{content}`")
    return find_clip(dataset, rig, action)


def _whole_clip(dataset: MotionDataset, record: ClipRecord) -> Item:
    """One clip at its FULL length, with its rig's conditioning.

    `dataset[i]` would apply the training window and the augmentation pipeline:
    a crop is exactly wrong here (the output length is the content's) and an
    augmentation is a different rig than the one being reported on. The pieces
    are the dataset's own, so the clip still arrives in the shape the statistics
    were fitted on -- rigid body, reduced, normalized.
    """
    anim = dataset._anim(record)
    resolved = dataset._resolved(record)
    raw, spec = extract_features(anim, resolved, dataset.features)
    normalizer = dataset._normalizer(record.skeleton, spec)
    view = ClipView(
        record=record,
        anim=anim,
        resolved=resolved,
        normalizer=normalizer,
        rest_frame=dataset._rest_frame_of(record.skeleton),
        clip=record.clip_id,
        rig=record.skeleton,
        root=dataset.root,
    )
    return Item(
        features=normalizer.normalize(raw),
        spec=spec,
        start=0,
        source_length=raw.shape[0],
        cond={c.name: c.extract(view) for c in dataset.conditioners},
        rig=record.skeleton,
    )


def subject_of(dataset: MotionDataset, rig: str) -> Subject:
    """``rig`` as `run_operation` samples on it.

    The rig's rest clip supplies the conditioning and the geometry; see `find_clip_of_rig` for why.
    """
    record = find_clip_of_rig(dataset, rig)
    item = _whole_clip(dataset, record)
    return Subject(
        template=dataset._anim(record), normalizer=dataset._normalizer(rig, item.spec), cond=collate([item]).cond,
    )


def decode_positions(
    model: Denoiser,
    process: Process,
    sampler: Sampler,
    dataset: MotionDataset,
    content_batch,
    rig: str,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    reconstruct: Any = None,
    guidance_scale: float = 1.0,
) -> np.ndarray:
    """``(F, J, 3)`` solved positions of `content_batch` decoded onto `rig`.

    What `run_retarget` does up to the solve, with nothing written: for
    metrics that decode more than once per pair.
    """
    [sample] = run_operation(
        Retarget(content_batch.x, content_batch.cond, guidance_scale),
        subject_of(dataset, rig),
        model=model,
        process=process,
        sampler=sampler,
        reconstruct=recipe.reconstruct_of(reconstruct, None),
        frames=content_batch.n_frames,
        device=device,
        generator=generator,
    )
    # Not `sample.anim`, which is None for a method without rotations: this raises, and names the ones to use.
    subject = sample.subject
    return sample.reconstructor.anim(sample.features, subject.normalizer.spec, subject.template).global_positions()


def run_retarget(
    model: Denoiser,
    process: Process,
    sampler: Sampler,
    dataset: MotionDataset,
    content: ClipRecord | str,
    target_rig: str,
    out_dir: str | Path,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    reconstruct: Any = None,
    guidance_scale: float = 1.0,
) -> RetargetResult:
    """Decode one clip's semantics onto another rig, and write the evidence.

    `content` is a `ClipRecord` or a `"<rig>/<action>"` string. `model` is
    expected to be on `device` already -- the caller owns it, and during
    training it is the model being trained.
    """
    entry = recipe.reconstruct_of(reconstruct, None)
    sample = functools.partial(
        run_operation,
        model=model,
        process=process,
        sampler=sampler,
        reconstruct=entry,
        device=device,
        generator=generator,
    )
    return write_retarget(sample, entry, dataset, content, target_rig, out_dir, guidance_scale)


def write_retarget(
    sample: Callable[..., list[Sampled]],
    reconstruct: Any,
    dataset: MotionDataset,
    content: ClipRecord | str,
    target_rig: str,
    out_dir: str | Path,
    guidance_scale: float = 1.0,
) -> RetargetResult:
    """Decode one clip's semantics onto another rig with ``sample``, and write the evidence.

    ``sample`` is called as ``sample(operation, subject, frames=...)``: `MotionPipeline.run`, or
    `run_operation` with its parts bound. ``reconstruct`` is the entry it reconstructs with, never None.
    ``content`` is a `ClipRecord` or a ``"<rig>/<action>"`` string.
    """
    method = entry_of(reconstruct)["type"]
    if not RECONSTRUCTORS.build(reconstruct).produces_rotations:
        # Checked BEFORE the sampler runs: a hundred steps to learn something knowable up front,
        # leaving two of the three files written, is worse than failing now.
        raise ValueError(
            f"`{method}` produces no rotations, so a retarget cannot be written as "
            "BVH. The recipe records `positions_ik` for exactly this reason."
        )

    record = _resolve(dataset, content)
    content_batch = collate([_whole_clip(dataset, record)])
    content_anim = dataset._anim(record)
    # The target rig, timed by the content clip: the motion's duration is the
    # content's, so writing it at the target clip's rate would misstate it.
    subject = subject_of(dataset, target_rig)
    template = dataclasses.replace(subject.template, fps=content_anim.fps)
    subject = dataclasses.replace(subject, template=template)

    operation = Retarget(content_batch.x, content_batch.cond, guidance_scale)
    [sampled] = sample(operation, subject, frames=content_batch.n_frames)

    features, spec = sampled.features, subject.normalizer.spec
    predicted = positions_from_features(features, spec)
    # Not `sampled.positions`, which would run the solve a second time: the
    # positions are read back off the animation the one solve produced.
    anim = sampled.anim
    solved = anim.global_positions()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{record.skeleton}_{record.action}{SEPARATOR}{target_rig}"
    # The op keeps the latent it pinned; the metrics compare `encode(generated)`
    # against exactly this tensor, so it has to be the injected one rather than
    # a second encode of the same content.
    latent = operation._latent.detach().cpu()

    npz = stem.with_suffix(".npz")
    np.savez_compressed(
        npz,
        predicted_positions=predicted,
        solved_positions=solved,
        latent=latent.numpy(),
        parents=template.parents,
        offsets=template.offsets,
        names=np.array(template.names),
        fps=np.array(template.fps),
        reconstruct=np.array(method),
        content_clip=np.array(record.clip_id),
        target_rig=np.array(target_rig),
    )

    # The animation exactly as generated: the BVH has no channels for a joint
    # the reduction left as a leaf.
    anim_path = stem.parent / f"{stem.name}.anim.npz"
    anim.save(anim_path)
    bvh = stem.with_suffix(".bvh")
    BVH.from_animation(anim).write(bvh)

    mp4 = stem.with_suffix(".mp4")
    # Imported here, not at the top: rendering is an optional extra
    # (`poseydon[render]`), and importing it eagerly would make matplotlib a
    # hard dependency of every `poseydon.ops` import.
    from poseydon.io.render import render_skeleton

    render_skeleton(
        mp4,
        template.parents,
        solved,
        fps=round(template.fps),
        title=f"{record.clip_id}{SEPARATOR}{target_rig}  ({method})",
        # The model's own contact channel, drawn on the joints it flagged. A
        # foot sliding while marked down is visible here and nowhere else.
        contacts=contact_flags_from(features, spec),
    )

    return RetargetResult(
        npz=npz,
        anim=anim_path,
        bvh=bvh,
        mp4=mp4,
        predicted_positions=predicted,
        solved_positions=solved,
        latent=latent,
        target_anim=anim,
        content_anim=content_anim,
        reconstruct=method,
    )
