"""Reading a corpus into feature windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from poseydon.augment.base import Augmentation, AugmentPipeline
from poseydon.build.index import ClipRecord, CorpusIndex
from poseydon.conditioners.base import Conditioner
from poseydon.conditioners.skeleton import NormalizationStats, TPose, Topology
from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.skeleton import (
    DEFAULT_CONTACT,
    ResolvedSkeleton,
    SkeletonManifest,
    contact_defaults,
    resolve,
)
from poseydon.core.spec import FeatureSpec
from poseydon.data.normalize import Normalizer
from poseydon.data.window import RandomCrop, Window
from poseydon.features import DEFAULT_FEATURES, extract_features
from poseydon.features.reduce import (
    JointReduction,
    apply_reduction,
    build_reduction,
    load_rules,
    load_still,
    reduction_layout,
)


@dataclass(frozen=True)
class ClipView:
    """What a conditioner sees for one item."""

    #: None for a rig with no corpus index behind it (`poseydon.pipeline`)
    record: ClipRecord | None
    anim: RigidBodyAnimation
    resolved: ResolvedSkeleton
    normalizer: Normalizer
    #: (J, D) normalized rest pose describing this rig
    rest_frame: np.ndarray
    #: record.clip_id, for a conditioner that needs to name the clip
    clip: str
    #: record.skeleton, likewise
    rig: str
    #: the corpus, for a conditioner that reads its caches
    root: Path


@dataclass(frozen=True)
class Item:
    """One windowed sample, before collation."""

    #: (T, J, D) normalized
    features: np.ndarray
    spec: FeatureSpec
    start: int
    source_length: int
    cond: dict[str, Any]
    #: The skeleton the sample was drawn from, for per-rig diagnostics.
    rig: str = ""


class MotionDataset:
    """Corpus index plus manifests to feature windows.

    Features are extracted at read time from the canonical animation, so the
    representation is a config choice with no re-ingest. Normalization statistics
    are LOADED per skeleton from `rigs/<Rig>/stats.npz` -- the moments a
    checkpoint was trained against, not moments refitted at startup -- and the
    clip is put in the shape those moments were measured on: rigid body, then
    reduced.
    """

    def __init__(
        self,
        index: CorpusIndex,
        root: str | Path,
        manifest_dir: str | Path,
        features: Sequence[str] = DEFAULT_FEATURES,
        window: Window | None = None,
        conditioners: Sequence[Conditioner] = (),
        augmentations: Sequence[Augmentation] = (),
        split: str | None = None,
        seed: int = 0,
        contact: Mapping | None = None,
    ) -> None:
        self.root = Path(root)
        self.manifest_dir = Path(manifest_dir)
        self.features = tuple(features)
        self.window = window or RandomCrop()
        self.conditioners: list[Conditioner] = list(conditioners)
        self.augment_pipeline = AugmentPipeline(augmentations)
        # The dataset's `labels.contact`: manifests carry no thresholds of their own.
        self.contact = contact
        self.records = index.query(split=split) if split else list(index.records)
        if not self.records:
            raise ValueError(f"no clips in the index for split={split!r}")

        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._manifests: dict[str, SkeletonManifest] = {}
        self._reductions: dict[str, JointReduction] = {}
        self._normalizers: dict[str, Normalizer] = {}
        self._anims: dict[str, RigidBodyAnimation] = {}
        self._rest_frames: dict[str, np.ndarray] = {}

        # The index knows each clip's frame count; only the frames the SCHEMA costs (`local_vel` consumes one) are not,
        # and they are constant across clips, so measure once on the first record rather than extract all 1145 clips.
        # The probe's clip stays in `self._anims`, where `spec` reaches for it next.
        first = self.records[0]
        self._frame_cost = first.n_frames - self._extract(first)[0].shape[0]

        # A clip yields more than one window under a deterministic policy, so the
        # dataset is indexed by (clip, window) rather than by clip.
        self._plan: list[tuple[int, int]] = []
        for clip_index, record in enumerate(self.records):
            frames = record.n_frames - self._frame_cost
            for window_index in range(self.window.count(frames)):
                self._plan.append((clip_index, window_index))

    @classmethod
    def from_corpus(
        cls, corpus: str | Path, *, index: CorpusIndex | None = None, split: str | None = "train",
        conditioners: Sequence[Conditioner] | None = None, contact: Mapping | None = DEFAULT_CONTACT, **options,
    ) -> MotionDataset:
        """A dataset from the folder `poseydon prepare` writes.

        The corpus keeps its rigs in `rigs/` and its index in `index.jsonl`; `index=None` reads that file.
        `conditioners=None` gives `Topology`, `TPose` and `NormalizationStats`: what AnyTop needs, and what a
        loss needs to undo the normalization. A dataset with its own contact thresholds passes `contact=`.
        `options` are the other arguments of `MotionDataset` (`features`, `window`, `augmentations`, `seed`).

        It leaves out what `poseydon train` takes from a config: the augmentations, the joint names and the
        blacklist of the dataset (`data.filter.blacklist`). To drop clips, pass
        `index=CorpusIndex.load(...).without(skeletons=..., clips=...)`.
        """
        corpus = Path(corpus)
        if index is None:
            index = CorpusIndex.load(corpus / "index.jsonl")
        if conditioners is None:
            conditioners = [Topology(), TPose(), NormalizationStats()]
        return cls(index, corpus, corpus / "rigs", split=split, conditioners=conditioners, contact=contact, **options)

    @property
    def spec(self) -> FeatureSpec:
        _, spec = self._extract(self.records[0])
        return spec

    def __len__(self) -> int:
        return len(self._plan)

    def set_worker_seed(self, worker_id: int) -> None:
        """Give this worker its own stream.

        `__init__` builds one Generator, and `fork` copies it into every
        dataloader worker -- so with `num_workers > 0` all workers drew the
        SAME crops and the same augmentations, silently reducing the effective
        variety of a batch by a factor of `num_workers`. Called from
        `worker_init_fn`.
        """
        self._rng = np.random.default_rng([self.seed, worker_id])

    def rest_action(self, skeleton: str) -> str:
        """The action of the rig's rest clip: the DECLARED one, or `bind_pose`.

        Read from `skeleton.npz`, not re-derived from the manifest:
        `build_skeleton` recorded the very action it reduced under, so the two
        cannot drift, and the read path stays clear of `build.corpus` (a
        build-time internal -- tests/build/test_layering.py).
        """
        with np.load(
            self.manifest_dir / skeleton / "skeleton.npz", allow_pickle=True
        ) as data:
            return str(data["rest_action"])

    def __getitem__(self, index: int) -> Item:
        clip_index, window_index = self._plan[index]
        record = self.records[clip_index]

        anim = self._anim(record)
        resolved = self._resolved(record)
        anim, resolved, edit = self.augment_pipeline.apply_structural(anim, resolved, self._rng)

        raw, spec = extract_features(anim, resolved, self.features)
        base_normalizer = self._normalizer(record.skeleton, spec)
        normalizer = edit.transport(base_normalizer)
        features = normalizer.normalize(raw)
        features = self.augment_pipeline.apply_features(features, spec, resolved, self._rng)

        start, length = self.window.bounds(features.shape[0], window_index, self._rng)
        window = features[start : start + length]

        rest_frame = edit.transport_row(self._rest_frame_of(record.skeleton), spec)

        view = ClipView(
            record=record,
            anim=anim,
            resolved=resolved,
            normalizer=normalizer,
            rest_frame=rest_frame,
            clip=record.clip_id,
            rig=record.skeleton,
            root=self.root,
        )
        return Item(
            features=window,
            spec=spec,
            start=start,
            source_length=features.shape[0],
            cond={c.name: c.extract(view) for c in self.conditioners},
            rig=record.skeleton,
        )

    def _manifest(self, skeleton: str) -> SkeletonManifest:
        if skeleton not in self._manifests:
            # Entity-first layout: `rigs/<Rig>/manifest.yaml`, not the flat
            # `rigs/<Rig>.yaml` the migration deleted.
            self._manifests[skeleton] = SkeletonManifest.load(
                self.manifest_dir / skeleton / "manifest.yaml", contact_defaults(self.contact)
            )
        return self._manifests[skeleton]

    def _rest_clip(self, skeleton: str) -> RigidBodyAnimation:
        """The rig's rest clip (declared, or the one-frame `bind_pose`), as a rigid body."""
        return RigidBodyAnimation.load(
            self.root / "clips" / skeleton / f"{self.rest_action(skeleton)}.npz"
        ).as_rigid_body(joint_translation="drop")

    def _reduction(self, skeleton: str) -> JointReduction:
        """The rig's reduction, built once and checked against `skeleton.npz`.

        `skeleton.npz` stores `reduction_source_of`, which is a `JointEdit`: it
        can transport statistics but cannot APPLY a reduction, because a
        COLLAPSE removal composes the victim's rotation into its parent and a
        reindex map carries no rotations. So the ops are rebuilt here and the
        stored map is used as a consistency check on them.

        Per RIG, not per clip. Removal is selected on `norm(offsets)`,
        `parents` and `names`; clips of one rig differ only by a rotation of
        the offsets, which leaves a norm unchanged. Same invariant
        `build_skeleton` and `build_stats` rely on.
        """
        if skeleton not in self._reductions:
            with np.load(
                self.manifest_dir / skeleton / "skeleton.npz", allow_pickle=True
            ) as data:
                stored = tuple(int(i) for i in data["reduction_source_of"])
                still = load_still(data)
                rules = load_rules(data)
            rest = self._rest_clip(skeleton)
            reduction = build_reduction(
                rest, rules, layout=reduction_layout(self.features), still=still
            )
            if reduction.source_of != stored:
                raise ValueError(
                    f"{skeleton}: the reduction built here does not match the one "
                    f"`skeleton.npz` records, so `stats.npz` would pair each joint's "
                    f"values with another joint's statistics. Rebuild stage 2."
                )
            self._reductions[skeleton] = reduction
        return self._reductions[skeleton]

    def _anim(self, record: ClipRecord) -> RigidBodyAnimation:
        """The clip as the statistics saw it: rigid body, then reduced.

        Both steps are load-bearing and ordered. `build_stats` fits on
        `as_rigid_body(joint_translation="drop")` and then reduces
        (`build/pipeline.py`); reading in any other shape normalizes against
        moments that were never measured on these values.

        `as_rigid_body` is a no-op on today's corpus -- stage 1's `EnforceRigid`
        already made every prepared clip rigid -- and stays here anyway: it is
        the form `build_stats` fits under, so a non-rigid clip appearing later
        must not silently diverge from it.
        """
        if record.clip_id not in self._anims:
            anim = RigidBodyAnimation.load(self.root / record.path)
            anim = anim.as_rigid_body(joint_translation="drop")
            self._anims[record.clip_id] = apply_reduction(
                anim, self._reduction(record.skeleton)
            )
        return self._anims[record.clip_id]

    def _resolved(self, record: ClipRecord) -> ResolvedSkeleton:
        return resolve(self._manifest(record.skeleton), self._anim(record).names)

    def _extract(self, record: ClipRecord) -> tuple[np.ndarray, FeatureSpec]:
        return extract_features(
            self._anim(record), self._resolved(record), self.features
        )

    def _normalizer(self, skeleton: str, spec: FeatureSpec) -> Normalizer:
        """Loaded, never fitted.

        Fitting walked every clip of the rig at startup. Worse than slow: a
        refit under a different `features:` than the checkpoint was trained
        with produces different moments, silently.
        """
        if skeleton not in self._normalizers:
            normalizer = Normalizer.load(self.manifest_dir / skeleton / "stats.npz")
            if normalizer.spec != spec:
                raise ValueError(
                    f"{skeleton}: stats.npz was fitted for {normalizer.spec} but this "
                    f"run declares {spec}. Refit the statistics under this run's `features:`."
                )
            self._normalizers[skeleton] = normalizer
        return self._normalizers[skeleton]

    def _extract_rest(self, skeleton: str) -> np.ndarray:
        """Frame 0 of the rig's rest clip, normalized.

        `manifest.rest_pose` is authored for all 73 Truebones rigs
        exactly so this is never guessed; a rig without one (`--data unimate`) has
        its bind pose, written by stage 1 as the one-frame `bind_pose` clip. `build_skeleton` copied that choice into
        `skeleton.npz`. The old fallback took the first clip the index happened
        to list, which for Crab -- whose rest pose is `__Walk.bvh` and whose
        first indexed clip is `attack1` -- described the rig with an attack
        pose. `stats.npz` is NOT the source: it records no rest frame.
        """
        manifest = self._manifest(skeleton)
        reduced = apply_reduction(self._rest_clip(skeleton), self._reduction(skeleton))
        if reduced.n_frames < 2:
            # A one-frame rest (an authored or FBX T-pose, a bind pose) has no
            # velocity to measure; held for a second frame, it is still, which
            # is what it is.
            reduced = RigidBodyAnimation.from_root_motion(
                rotations=np.repeat(reduced.rotations[:1], 2, axis=0),
                root_pos=np.repeat(reduced.root_pos[:1], 2, axis=0), offsets=reduced.offsets,
                parents=reduced.parents, names=reduced.names, fps=reduced.fps,
            )
        raw, spec = extract_features(
            reduced, resolve(manifest, reduced.names), self.features
        )
        return self._normalizer(skeleton, spec).normalize(raw[:1])[0]

    def _rest_frame_of(self, skeleton: str) -> np.ndarray:
        if skeleton not in self._rest_frames:
            self._rest_frames[skeleton] = self._extract_rest(skeleton)
        return self._rest_frames[skeleton]
