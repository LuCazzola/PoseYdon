"""One character's round trip in Python, in memory.

A `Rig` joins the preparation (`poseydon.build.prepare`), the reduction (`poseydon.features.reduce`), the features, the
statistics and the way back (`poseydon.export.rig.RigRecord`) for one character. It changes none of them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from poseydon.build.prepare import PrepareChain, RigEvidence
from poseydon.build.run import chain_for
from poseydon.core.animation import Animation, RigidBodyAnimation
from poseydon.core.rotations import QUAT_IDENTITY
from poseydon.core.skeleton import DEFAULT_CONTACT, SkeletonManifest, contact_defaults, resolve
from poseydon.data.normalize import BlockPolicy, Normalizer
from poseydon.export.rig import RigRecord, in_order
from poseydon.features import DEFAULT_FEATURES, extract_features
from poseydon.features.recover import features_to_anim
from poseydon.features.reduce import (
    DEFAULT_RULES,
    DropEndSites,
    DropStill,
    JointReduction,
    ReduceRule,
    apply_reduction,
    build_reduction,
    reduction_layout,
    still_joints,
)
from poseydon.io.bvh import BVH

__all__ = ["PreparedClip", "Rig"]

#: The chain and normalization of `configs/build.yaml`, with one difference: `ground` stands the
#: rig on its lowest joint, not on its mesh, which only a prepared corpus caches.
DEFAULT_PREPARE = ("up_axis", "rest_relative", "promote_root", "enforce_rigid", "face_rest_axis", "face_axis",
                   "centre_xz", "scale", "ground")
DEFAULT_NORMALIZE = (BlockPolicy("foot_contact", center=False, scale="none"),)

_NO_CLIPS = "a Rig fits its normalization statistics from its clips: give at least one clip of two frames or more"


@dataclass(frozen=True)
class PreparedClip:
    """A clip in the standard form, every joint, with what the preparation took out of it (`params`)."""

    anim: Animation
    params: dict
    #: The chain that prepared it, or None when that is not known (a clip read from a corpus by hand).
    chain: PrepareChain | None = None


def _skeleton(offsets: np.ndarray, parents: np.ndarray, names: Sequence[str], fps: float) -> RigidBodyAnimation:
    """One frame of a rest skeleton: identity rotations, the root at the origin."""
    return RigidBodyAnimation.from_root_motion(
        rotations=np.tile(QUAT_IDENTITY, (1, len(names), 1)), root_pos=np.zeros((1, 3)), offsets=offsets,
        parents=np.asarray(parents).astype(np.int32), names=tuple(names), fps=fps)


def _reduced(anim: Animation, reduction: JointReduction) -> RigidBodyAnimation:
    """``anim`` made rigid, in the record's joint order, then reduced."""
    return apply_reduction(
        in_order(anim, reduction.source_names).as_rigid_body(joint_translation="drop"), reduction)


@dataclass(frozen=True)
class Rig:
    """One character: its preparation, its reduction, its statistics, and the way back to the source rig."""

    manifest: SkeletonManifest
    #: A `Rig` made from files has no corpus behind it, so `record.prepare` and `record.asset` do not work there.
    record: RigRecord
    normalizer: Normalizer
    #: The reduced rest skeleton.
    template: RigidBodyAnimation
    #: The rest pose in the standard form, every joint, where the character stands.
    rest: PreparedClip
    blocks: tuple[str, ...] = DEFAULT_FEATURES

    @classmethod
    def from_files(
        cls,
        rest: str | Path | Animation,
        clips: Iterable[str | Path | Animation],
        manifest: str | Path | Mapping | SkeletonManifest,
        *,
        blocks: Sequence[str] = DEFAULT_FEATURES,
        prepare: Sequence = DEFAULT_PREPARE,
        reduce: Sequence[ReduceRule] = DEFAULT_RULES,
        normalize: Sequence[BlockPolicy] = DEFAULT_NORMALIZE,
        contact: Mapping | None = DEFAULT_CONTACT,
    ) -> Rig:
        """A `Rig` from a rest pose, a few clips and the character's manifest.

        ``rest`` and each of ``clips`` is a BVH file or an `Animation`; the statistics are fitted on ``clips``.
        ``manifest`` is a YAML file, a mapping with its keys or a `SkeletonManifest` (`SkeletonManifest.load`); a
        ``contact`` in it wins over the argument ``contact``.
        ``prepare`` cannot hold a stage that reads the skin (`prune_unskinned`), since files give none here. With the
        default chain the features equal those `MotionDataset` reads from a corpus built from the same files, when that
        corpus grounds the rig on its joints (``mode: joints`` of its `ground` stage, or ``ground: joints`` in the
        manifest, which wins) and no ``clips:`` op cut or dropped one of the rig's clips. A corpus that grounds on the
        mesh can stand the rig at another height.
        """
        clips = list(clips)
        if not clips:
            raise ValueError(_NO_CLIPS)
        clips = [c if isinstance(c, Animation) else BVH.read(c).to_animation() for c in clips]
        for clip in clips[1:]:
            if not math.isclose(clip.fps, clips[0].fps, rel_tol=1e-3):
                raise ValueError(f"a Rig's clips share one frame rate, not {clips[0].fps:g} and {clip.fps:g} fps")
        manifest = SkeletonManifest.load(manifest, contact_defaults(contact))
        folder = None if manifest.source is None else manifest.source.parent
        channels = None
        if not isinstance(rest, Animation):
            file = BVH.read(rest)
            rest, channels = file.to_animation(), file.channels
        chain = chain_for(prepare, channels)
        params = chain.fit_rig(rest, resolve(manifest, rest.names), evidence=RigEvidence(tuple(clips)))

        def standard(anim: Animation) -> RigidBodyAnimation:
            prepared, _ = chain.apply(anim, resolve(manifest, anim.names), params)
            return prepared.as_rigid_body(joint_translation="drop")

        rest_clip = PreparedClip(*chain.apply(rest, resolve(manifest, rest.names), params), chain=chain)
        standard_rest = rest_clip.anim.as_rigid_body(joint_translation="drop")
        standard_clips = [standard(clip) for clip in clips]
        # The arguments of `build_skeleton` (`poseydon.build.pipeline`), so a corpus and a `Rig` reduce alike.
        still = still_joints(
            [*standard_clips, standard_rest],
            next((rule.degrees for rule in reduce if isinstance(rule, DropStill)), None),
            protected=[*manifest.foot_joints, *(n for pair in manifest.facing for n in (pair.right, pair.left))],
            tolerance=next((rule.tolerance for rule in reduce if isinstance(rule, DropEndSites)), 1e-8),
        )
        reduction = build_reduction(standard_rest, reduce, layout=reduction_layout(blocks), still=still)
        record = RigRecord(
            corpus=folder, rig=manifest.name, chain=chain, params=params, reduction=reduction,
            reduction_rules=tuple(reduce),
            rest={"names": np.array(rest.names), "parents": np.asarray(rest.parents), "offsets": rest.offsets},
        )

        arrays, spec = [], None
        for clip in standard_clips:
            reduced = _reduced(clip, reduction)
            features, spec = extract_features(reduced, resolve(manifest, reduced.names), blocks)
            arrays.append(features)
        if not sum(len(a) for a in arrays):
            raise ValueError(_NO_CLIPS)

        reduced = _reduced(standard_rest, reduction)
        template = _skeleton(reduced.offsets, reduced.parents, reduced.names, clips[0].fps)
        return cls(manifest, record, Normalizer.fit(arrays, spec, list(normalize)), template, rest_clip, tuple(blocks))

    @classmethod
    def load(
        cls,
        corpus: str | Path,
        rig: str,
        *,
        blocks: Sequence[str] = DEFAULT_FEATURES,
        contact: Mapping | None = DEFAULT_CONTACT,
        rigs_dir: str | Path | None = None,
    ) -> Rig:
        """A `Rig` from a prepared corpus, with the statistics its models are trained on.

        A rig with no statistics, or with statistics that are not finite because it has no training clip, raises.
        """
        corpus = Path(corpus)
        rigs_dir = Path(rigs_dir) if rigs_dir is not None else corpus / "rigs"
        record = RigRecord.load(corpus, rig, layout=reduction_layout(blocks), rigs_dir=rigs_dir)
        # Without it the chain is empty, and `prepare` would return the raw clip.
        if not (rigs_dir / rig / "preproc.npz").is_file():
            raise FileNotFoundError(rigs_dir / rig / "preproc.npz")
        stats = rigs_dir / rig / "stats.npz"
        if not stats.is_file():
            raise FileNotFoundError(
                f"{rig}: no statistics at {stats}: stage 2 did not run for this rig or refused it, and `poseydon prepare` says why"
            )
        folder = corpus / "clips" / rig
        first = next(iter(sorted(folder.glob("*.npz"))), None)
        if first is None:
            raise FileNotFoundError(f"no clip to read the frame rate from in {folder}")
        with np.load(first) as data:
            fps = float(data["fps"])
        with np.load(rigs_dir / rig / "skeleton.npz", allow_pickle=True) as data:
            full = _skeleton(data["offsets"], data["parents"], [str(n) for n in data["names"]], fps)
            rest_action = str(data["rest_action"])
        normalizer = Normalizer.load(stats)
        # A corpus built before stage 2 refused such a rig still holds the file.
        if not (np.isfinite(normalizer.mean).all() and np.isfinite(normalizer.std).all()):
            raise ValueError(
                f"{rig}: its statistics are not finite, because it has no training clip (a clip of two frames or more) in {corpus}"
            )
        return cls(
            SkeletonManifest.load(rigs_dir / rig / "manifest.yaml", contact_defaults(contact)),
            record,
            normalizer,
            apply_reduction(full, record.reduction),
            PreparedClip(Animation.load(folder / f"{rest_action}.npz"), {}, chain=record.chain),
            tuple(blocks),
        )

    @property
    def source_channels(self) -> tuple[tuple[str, ...], ...] | None:
        """The source BVH's CHANNELS layout, for writing a restored clip (`RigRecord.source_channels`)."""
        return self.record.source_channels

    def prepare(self, clip: Animation) -> PreparedClip:
        """A clip of the source rig in the standard form, every joint."""
        chain = self.record.chain
        return PreparedClip(*chain.apply(clip, resolve(self.manifest, clip.names), self.record.params), chain=chain)

    def features(self, clip: PreparedClip, *, keep_last: bool = False) -> np.ndarray:
        """The normalized ``(frames, joints, dim)`` features of a prepared clip.

        A velocity costs the last frame, as in training. ``keep_last`` first holds the last pose for one more frame,
        so the features have the clip's own frame count.
        """
        anim = _reduced(clip.anim, self.record.reduction)
        if keep_last:
            anim = RigidBodyAnimation.from_root_motion(
                rotations=np.concatenate([anim.rotations, anim.rotations[-1:]]),
                root_pos=np.concatenate([anim.root_pos, anim.root_pos[-1:]]),
                offsets=anim.offsets, parents=anim.parents, names=anim.names, fps=anim.fps)
        features, spec = extract_features(anim, resolve(self.manifest, anim.names), self.blocks)
        if spec != self.normalizer.spec:
            raise ValueError(
                f"{self.record.rig}: the statistics were fitted for {self.normalizer.spec} but this Rig declares "
                f"{spec}. Refit the statistics under these `blocks`."
            )
        return self.normalizer.normalize(features)

    def rest_frame(self) -> np.ndarray:
        """The normalized ``(joints, dim)`` features of the rest pose, which tell a model what the character looks like."""
        return self.features(self.rest, keep_last=True)[0]

    def recover(self, features: np.ndarray, *, like: PreparedClip | None = None) -> RigidBodyAnimation:
        """Features back to motion on the reduced skeleton.

        Features hold no absolute place, so the path starts at the XZ origin; with ``like``, it starts where ``like``
        starts, at ``like``'s frame rate.
        """
        template = self.template
        if like is not None:
            template = _skeleton(template.offsets, template.parents, template.names, like.anim.fps)
        anim = features_to_anim(self.normalizer.denormalize(features), self.normalizer.spec, template)
        if like is None:
            return anim
        root_pos = anim.root_pos.copy()
        root_pos[:, [0, 2]] += _reduced(like.anim, self.record.reduction).root_pos[0, [0, 2]]
        return RigidBodyAnimation.from_root_motion(
            rotations=anim.rotations, root_pos=root_pos, offsets=anim.offsets, parents=anim.parents,
            names=anim.names, fps=anim.fps)

    def restore(self, anim: Animation, *, like: PreparedClip | None = None) -> Animation:
        """Motion of the reduced or the prepared rig back onto the source rig, in the source's space.

        With ``like``, it takes that clip's own facing, its joint translation and the motion of the joints
        `prune_unskinned` removed. The last two come back only on a clip of ``like``'s own frame count, as
        `RigRecord.restore` does it.
        """
        if like is None:
            return self.record.restore(anim)
        return dataclasses.replace(self.record, clip_params={"like": like.params}).restore(anim, facing_from="like")
