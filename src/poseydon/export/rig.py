"""Everything recorded about one rig, and moving its clips between spaces.

A clip lives in one of three spaces: the model view (reduced, canonical), prepared (every joint, canonical)
and source (the user's rig, as supplied). `RigRecord.expand` and `RigRecord.restore` move it between them, and
a format's ``from_animation`` (`BVH`, `FBX`, `GLB`) writes it.

The record also holds what a file needs and a clip does not carry: a source BVH's CHANNELS layout
(`RigRecord.source_channels`) and the rest asset a clip is written onto (`RigRecord.asset`). A restored clip is
in that asset's space and drives its nodes by name; `RigRecord.placement` puts a prepared one in canonical space.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from poseydon.build.authority import ArtifactUnavailableError
from poseydon.build.corpus import rig_cache
from poseydon.build.prepare import PrepareChain, RigTransform, merge_params, similarity
from poseydon.build.sources import REST_FBX, REST_GLB
from poseydon.core.animation import Animation, RigidBodyAnimation
from poseydon.core.rotations import QUAT_IDENTITY
from poseydon.core.skeleton import SkeletonManifest, resolve
from poseydon.features.reduce import build_reduction, invert_reduction, load_rules, load_still


def in_order(anim: Animation, names: Sequence[str]) -> Animation:
    """``anim`` with its joints in the order of ``names``, or unchanged when its joints are not those of ``names``."""
    names = tuple(names)
    # A corpus with `bfs_order` records its joints as the BVH reads back, depth first; the chain returns them
    # breadth first, and `apply_reduction` compares ordered names, so its caller has to order the joints first.
    if tuple(anim.names) != names and set(anim.names) == set(names):
        take = [anim.names.index(name) for name in names]
        parents = [names.index(anim.names[anim.parents[j]]) if anim.parents[j] >= 0 else -1 for j in take]
        anim = Animation(anim.rotations[:, take], anim.translations[:, take], anim.offsets[take],
                         np.array(parents, dtype=np.int32), names, anim.fps)
    return anim


@dataclass
class RigRecord:
    """One rig as the corpus recorded it: its reduction, its preparation
    parameters and, for FBX or GLB, its rest asset.

    It holds no file: ``expand`` and ``restore`` return plain animations, and
    `BVH.from_animation`, `FBX.from_animation` or `GLB.from_animation` write them.
    """

    #: None for a `Rig` whose manifest was made in Python.
    corpus: Path | None
    rig: str
    chain: PrepareChain
    params: dict
    reduction: object
    clip_params: dict = field(default_factory=dict)
    #: The reduce rules `skeleton.npz` records, the dataset's when stage 2 ran.
    reduction_rules: tuple = ()
    #: The source rig's rest skeleton (`RigTransform.rest`).
    rest: dict = field(default_factory=dict)
    #: The folder holding `<Rig>/` (a data config's `paths.rigs`); `load` sets it.
    rigs_dir: Path | None = None

    @classmethod
    def load(cls, corpus: str | Path, rig: str, layout: str = "rot6d_joint",
             rigs_dir: str | Path | None = None) -> RigRecord:
        """``layout`` is the rotation block the model's features use: it
        decides which joints the model view drops (`build_reduction`).
        ``rigs_dir`` is the folder holding the rig's `skeleton.npz`, `preproc.npz` and
        `manifest.yaml` (a data config's `paths.rigs`), `<corpus>/rigs` by default."""
        corpus = Path(corpus)
        rigs_dir = Path(rigs_dir) if rigs_dir is not None else corpus / "rigs"
        skeleton = rigs_dir / rig / "skeleton.npz"
        if not skeleton.is_file():
            raise FileNotFoundError(skeleton)
        with np.load(skeleton, allow_pickle=True) as data:
            names = tuple(str(x) for x in data["names"])
            rest = RigidBodyAnimation.from_root_motion(
                rotations=np.tile(QUAT_IDENTITY, (1, len(names), 1)),
                root_pos=np.zeros((1, 3)), offsets=data["offsets"],
                parents=data["parents"].astype(np.int32), names=names, fps=1.0)
            rules = load_rules(data)
            reduction = build_reduction(rest, rules, layout=layout, still=load_still(data))
        prep = rigs_dir / rig / "preproc.npz"
        params, clip_params, chain, source_rest = {}, {}, PrepareChain(()), {}
        if prep.is_file():
            transform = RigTransform.load(prep)
            params, clip_params, chain = transform.rig_params, transform.clip_params, transform.prepare_chain()
            source_rest = transform.rest
        # Inversion reads the persisted parameters, so the chain needs neither
        # this rig's channel layout nor its promotion target -- only the stages
        # and their order, which preproc.npz records as built.
        return cls(corpus, rig, chain, params, reduction, clip_params, reduction_rules=rules, rest=source_rest,
                   rigs_dir=rigs_dir)

    @property
    def _model_names(self) -> tuple[str, ...]:
        return tuple(self.reduction.source_names[i] for i in self.reduction.source_of)

    @property
    def source_channels(self) -> tuple[tuple[str, ...], ...] | None:
        """The source BVH's CHANNELS layout, for writing a restored clip: the declaration is the writer's job, not `restore`'s.

        A joint the source gave position channels gets them back, with the clip's own translation where the clip recorded one and
        the rest offset otherwise.

        ``None`` (the writers' default layout) where the source has no layout (`fbx_cache`): the one `EnforceRigid` then infers is
        on the pruned joints, not on a restored clip's. ``None`` too for a recorded layout whose joint count differs.
        """
        enforce = self.params.get("enforce_rigid", {})
        recorded = enforce.get("source_channels")
        restored = self.params.get("prune_unskinned", {}).get("source_names")
        if (recorded is None or "inferred" in enforce
                or (restored is not None and len(recorded) != len(restored))):
            return None
        return tuple(tuple(spec) for spec in recorded)

    @property
    def fixed(self) -> tuple[str, ...]:
        """Joints a restored clip holds by structure, not by value: the chain
        above a promoted root and its dead branches (`PromoteRoot`), and the
        roots rig cleanup removed above the real one (`prune_unskinned`). A BVH
        has to give them the motion `restore` puts on them: the source's own for
        a removed root that a clip's record replays, else one that follows the
        body. An FBX or GLB of a restored clip holds only `held`. One of a
        prepared clip (`placement`) holds all of these at the asset's own rest
        transform (``from_animation``'s ``fixed``), where a static locator
        really is, and drives the body's root absolutely."""
        promote = self.params.get("promote_root", {})
        prune = self.params.get("prune_unskinned", {})
        roots = [n for n, kind in zip(prune.get("removed", ()), prune.get("kind", ())) if kind == "root"]
        names = list(promote.get("names", ())[:-1]) + list(promote.get("dead_names", ())) + roots
        return tuple(str(n) for n in names)

    @property
    def asset(self) -> Path:
        """The file a clip is written onto: the rig's rest asset
        (`tools/build_rest_fbx.py`), mesh and skin included. An FBX rig's is
        its vendor FBX held in the rest pose, a GLB rig's its GLB holding only
        its rest clip; its suffix says which writer takes it."""
        if self.corpus is None:
            raise ArtifactUnavailableError(
                "corpus", self.rig, "source", "fbx", "the rig was made in Python and has no prepared corpus")
        folder = rig_cache(self.corpus, self.rig)
        found = [folder / name for name in (REST_FBX, REST_GLB) if (folder / name).is_file()]
        if len(found) > 1:
            raise ValueError(f"{folder} holds both {REST_FBX} and {REST_GLB}: delete the stale one")
        if found:
            return found[0]
        raise ArtifactUnavailableError(
            "corpus", self.rig, "source", "fbx", f"{folder / REST_FBX} (or {REST_GLB}) is missing (build the rig's rest asset)"
        )

    def held(self, n_frames: int, facing_from: str | None = None) -> tuple[str, ...]:
        """`fixed` without the removed roots that `restore` replays for a clip of ``n_frames`` restored with ``facing_from``'s
        record: a GLB or an FBX drives those (``from_animation``'s ``fixed``). A clip that `placement` returns replays no
        translation: its file holds every one of `fixed`."""
        if facing_from is None:
            return self.fixed
        prune = self.params_for(facing_from).get("prune_unskinned", {})
        translations = prune.get("translations")
        if translations is None or len(translations) != n_frames:
            return self.fixed
        roots = {str(n) for n, kind in zip(prune["removed"], prune["kind"]) if kind == "root"}
        return tuple(n for n in self.fixed if n not in roots)

    def expand(self, anim: Animation) -> Animation:
        """The model view -> the prepared clip, every joint, still canonical."""
        if tuple(anim.names) != self._model_names:
            raise ValueError(f"{self.rig}: animation does not match the reduced model topology")
        return invert_reduction(anim, self.reduction)

    def params_for(self, clip: str | None = None) -> dict:
        """The rig's parameters, with ``clip``'s own on top (`merge_params`)."""
        if clip is None:
            return {name: dict(value) for name, value in self.params.items()}
        if clip not in self.clip_params:
            raise KeyError(f"unknown clip `{clip}` for rig `{self.rig}`")
        return merge_params(self.params, self.clip_params[clip])

    def prepare(self, anim: Animation) -> Animation:
        """A clip of the source rig -> the prepared clip, every joint, canonical: `restore`'s way back in.

        A clip added after the corpus was built is prepared with what the corpus recorded, not refitted: the
        joints rig cleanup kept, the rig's scale and the rig's rest skeleton, whose offsets replace the clip's own
        bind. So it lands on the corpus's skeleton however few clips come with it; only the clip-scoped stages
        (facing, centring, grounding) fit on it. It must name every joint of the source rig, in any order.
        """
        if not self.rest:
            raise ValueError(f"`{self.rig}`'s preproc.npz records no rest skeleton: prepare the corpus again")
        names = [str(n) for n in self.rest["names"]]
        missing = [n for n in names if n not in anim.names]
        if missing:
            raise ValueError(f"{self.rig}: the clip lacks {len(missing)} of the rig's joints ({', '.join(missing[:4])})")
        order = [anim.names.index(n) for n in names]
        anim = Animation(anim.rotations[:, order], anim.translations[:, order], self.rest["offsets"].copy(),
                         self.rest["parents"].astype(np.int32), tuple(names), anim.fps)
        manifest = SkeletonManifest.load(self.rigs_dir / self.rig / "manifest.yaml")
        prepared, _ = self.chain.apply(anim, resolve(manifest, anim.names), self.params_for())
        return prepared

    def restore(self, anim: Animation, facing_from: str | None = None, rigid: bool = False) -> Animation:
        """The model view or a prepared clip -> the source rig, in source space.

        ``facing_from=<action>`` restores with that clip's own parameters: its
        recorded yaw and, on a clip of its length, the motion of the joints
        `prune_unskinned` removed and the joint translation `enforce_rigid`
        dropped. ``rigid`` leaves out both translations, the removed joints' and
        the dropped one; the removed joints' rotation stays. Without
        ``facing_from``, the rig-level facing (the rest pose's), those joints at
        their bind and rigid bones. A prepared clip's joints are taken by name,
        in any order, so what `prepare` returns can be passed as it is.
        """
        if tuple(anim.names) == self._model_names:
            current = self.expand(anim)
        elif set(anim.names) == set(self.reduction.source_names):
            current = in_order(anim, self.reduction.source_names)
        else:
            raise ValueError(f"{self.rig}: animation is neither the model view nor the prepared rig")
        params = self.params_for(facing_from)
        if rigid and "enforce_rigid" in params:
            params["enforce_rigid"] = {k: v for k, v in params["enforce_rigid"].items() if k != "dropped"}
        if rigid and "prune_unskinned" in params:
            params["prune_unskinned"] = {k: v for k, v in params["prune_unskinned"].items() if k != "translations"}
        running = list(reversed(self.chain.stages))
        if facing_from is None and "face_axis" not in params:
            raise KeyError(
                f"`{self.rig}`'s preproc.npz records no rig-level facing, so a "
                "generated clip has no frame to be restored into; pass "
                "`facing_from` to borrow a recorded clip's yaw, or prepare the "
                "corpus again"
            )
        # A missing inverse parameter must not fall back to `{}`: a silent no-op for `enforce_rigid`, an opaque
        # KeyError inside the stage for the rest. Name what is absent; the usual cause is a corpus prepared by an older
        # chain than the one being inverted with.
        missing = [stage.name for stage in running if stage.name not in params]
        if missing:
            raise KeyError(
                f"`{self.rig}` has no recorded parameters for preparation "
                f"stage(s) {', '.join(missing)}; this corpus was prepared by a "
                "different chain than the one being inverted with, so prepare "
                "it again"
            )
        for stage in running:
            current = stage.invert(current, params[stage.name])
        return current

    def placement(self, anim: Animation, facing_from: str | None = None) -> tuple[Animation, np.ndarray]:
        """The model view or a prepared clip as the asset takes it in canonical
        space: the clip restored to the source rig, and the 4x4 similarity that
        puts the source back where the clip stands (`FBX.from_animation`'s
        ``space``), mesh included.

        Every stage moves, turns or scales the whole clip or re-frames joints
        without moving them, so the restored clip and the prepared one are one
        similarity apart; it is solved on every joint and frame, not composed
        from the stages.
        """
        prepared = self.expand(anim) if tuple(anim.names) == self._model_names else anim
        restored = self.restore(prepared, facing_from=facing_from, rigid=True)
        names = [n for n in prepared.names if n in restored.names]
        source = restored.global_positions()[:, [restored.names.index(n) for n in names]]
        target = prepared.global_positions()[:, [prepared.names.index(n) for n in names]]
        scale, rotation, translation = similarity(source.reshape(-1, 3), target.reshape(-1, 3))
        space = np.eye(4)
        space[:3, :3], space[:3, 3] = scale * rotation, translation
        return restored, space
