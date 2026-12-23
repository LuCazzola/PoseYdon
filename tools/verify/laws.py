"""Loss laws: what each lossy stage of the pipeline is defined to do to a clip's joints.

Written here from each stage's stated definition, on world matrices, and never
imported from `poseydon.build` or `poseydon.features`: running the pipeline's own code
would make the reference circular. `expected_pose` is the source clip with every lossy
stage of a rig applied; the pipeline's file must equal it (docs/parallax/pages/user-guide/verification.md).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class SourcePose:
    """Joints in the user's rig: ``world`` is ``(F, J, 4, 4)``, ``rest`` ``(J, 4, 4)`` the dataset's rest pose
    (bone offsets, bind rotations). ``asset`` is the pose of the file the clip is written onto (its node scale,
    and the transform of the ``held`` joints); it defaults to ``rest``, which it equals where the dataset's
    rest pose is that asset. ``held`` given at construction names nodes no stage drives (outside the skeleton):
    they are held at ``asset``'s transform before the laws and again after them, under the parents the laws
    left; `promote_root` and `prune_unskinned` add the joints they hold. ``local_scale``: the file keeps each
    node's local scale, as a GLB does, not the asset's world scale, as an FBX does; a joint's frame is then its
    whole linear part, shear included."""

    names: tuple[str, ...]
    parents: np.ndarray
    world: np.ndarray
    rest: np.ndarray
    held: tuple[str, ...] = ()
    asset: np.ndarray | None = None
    local_scale: bool = False

    @property
    def placed(self) -> np.ndarray:
        return self.rest if self.asset is None else self.asset


@dataclass
class MissingLaw:
    stage: str


#: Stages that move, turn, scale or re-label the whole clip and are inverted to float precision.
LOSSLESS = frozenset({
    "up_axis", "rest_relative", "bfs_order", "face_rest_axis", "face_axis", "centre_xz", "centre_xz_clip",
    "scale", "ground", "ground_clip", "bone_relative",
})


def _scale(m: np.ndarray) -> np.ndarray:
    return np.linalg.norm(m[..., :3, :3], axis=-2)


def _rot(m: np.ndarray) -> np.ndarray:
    return m[..., :3, :3] / _scale(m)[..., None, :]


def _frame(pose: SourcePose, m: np.ndarray) -> np.ndarray:
    return m[..., :3, :3] if pose.local_scale else _rot(m)


def _unframe(pose: SourcePose, m: np.ndarray) -> np.ndarray:
    """The inverse of `_frame`: not its transpose, as under an unevenly scaled parent the frame is sheared."""
    return np.linalg.inv(_frame(pose, m))


def _bone(pose: SourcePose, m: np.ndarray) -> np.ndarray:
    """The rotation a rigid bone turns with: under ``local_scale`` the polar rotation of the frame, a mirrored
    one made proper by negating its x axis first, so that no shear or stretch above changes a bone's length."""
    if not pose.local_scale:
        return _rot(m)
    flip = np.ones((*m.shape[:-2], 3))
    flip[..., 0] = np.where(np.linalg.det(m[..., :3, :3]) < 0, -1.0, 1.0)
    u, _, vt = np.linalg.svd(m[..., :3, :3] * flip[..., None, :])
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def _scaled(turn: np.ndarray, above: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The frame ``above @ R @ D``, ``R`` orthogonal and ``D = diag(scale)``, whose polar rotation is ``turn``.
    With ``above^-1 turn D = R H``, the polar decomposition, that frame is ``turn @ (D H^-1 D)``: a rotation times
    a symmetric positive matrix."""
    u, _, vt = np.linalg.svd(np.linalg.solve(np.broadcast_to(above, turn.shape), turn) * scale)
    return above @ (u @ vt * scale)


def _turn(pose: SourcePose, j: int, frame: np.ndarray) -> None:
    pose.world[:, j, :3, :3] = frame if pose.local_scale else frame * _scale(pose.world[:, j])[:, None, :]


def _rest_bind(pose: SourcePose, j: int, p: int) -> np.ndarray:
    """``j``'s rest frame relative to its parent's."""
    return _unframe(pose, pose.rest[p]) @ _frame(pose, pose.rest[j]) if p >= 0 else _frame(pose, pose.rest[j])


def _hold(pose: SourcePose, names: Sequence[str]) -> SourcePose:
    """``pose`` with ``names`` held: each is its parent's world times its transform in the asset."""
    world, at = pose.world.copy(), pose.placed
    for j, name in enumerate(pose.names):
        if name in names:
            p = int(pose.parents[j])
            world[:, j] = at[j] if p < 0 else world[:, p] @ (np.linalg.inv(at[p]) @ at[j])
    return replace(pose, world=world, held=(*pose.held, *names))


def promote_root(pose: SourcePose, params: dict) -> SourcePose:
    """The locator chain above the promoted root and its dead branches are not in the model: the file
    holds them at the asset's own transform. ``params``: ``chain``, ``dead`` (joint names)."""
    return _hold(pose, [*params["chain"], *params["dead"]])


def _all_removed_above(pose: SourcePose, params: dict) -> list[bool]:
    """Per joint, whether every joint above it is removed. The skeleton is `prune_unskinned`'s ``source_names``
    (every joint without them); a node outside it is no parent."""
    removed = set(params.get("removed", ()))
    skeleton = {str(n) for n in params["source_names"]} if "source_names" in params else set(pose.names)

    def above(j: int) -> bool:
        p = int(pose.parents[j])
        return p < 0 or pose.names[p] not in skeleton or (pose.names[p] in removed and above(p))

    return [above(j) for j in range(len(pose.names))]


def _replayed(pose: SourcePose, params: dict) -> frozenset[str]:
    """The removed joints that come back exactly, by `prune_unskinned`'s ``params``: where its ``replayed`` is
    true, each one, but no root (``kind`` ``root``) under its ``roots_held``."""
    if not params.get("replayed"):
        return frozenset()
    kind = dict(zip(params.get("removed", ()), params.get("kind", ())))
    held = params.get("roots_held", True)
    return frozenset(n for n in pose.names if n in kind and not (held and kind[n] == "root"))


def enforce_rigid(pose: SourcePose, params: dict) -> SourcePose:
    """Constant bone lengths, only the root moves: a joint keeps its rotation and sits at
    ``p_parent + R_parent o`` with ``o`` the rest offset in the parent's rest frame; a joint with no driven
    parent keeps its position. Runs after the laws that turn joints, on the rotations they left.

    ``replayed`` (a clip restored with its own record) gives every joint not ``removed`` (by rig cleanup)
    its own offset instead, frame by frame: from its nearest ancestor not removed, ``a``, as ``source`` (the
    clip before any law) has it in ``a``'s frame. A removed joint in ``back`` (those `prune_unskinned` replays)
    takes its own offset too, but from its direct parent, removed or not; with no driven parent, as a replayed
    root or a joint under a held one, it keeps its position. Without ``replayed``, ``back`` is
    ignored. ``params``: ``replayed``, ``source``, ``removed``, ``back``."""
    world = pose.world.copy()
    source = params["source"] if params.get("replayed") else None
    removed, back = set(params.get("removed", ())), params.get("back", frozenset())
    for j, name in enumerate(pose.names):
        p = int(pose.parents[j])
        if source is not None and (name not in removed or name in back):
            while name not in back and p >= 0 and pose.names[p] in removed:
                p = int(pose.parents[p])
            if name not in pose.held and p >= 0 and pose.names[p] not in pose.held:
                own = np.linalg.solve(_bone(pose, source[:, p]), (source[:, j, :3, 3] - source[:, p, :3, 3])[..., None])[..., 0]
                world[:, j, :3, 3] = world[:, p, :3, 3] + np.einsum("fab,fb->fa", _bone(pose, world[:, p]), own)
        elif name not in pose.held and p >= 0 and pose.names[p] not in pose.held:
            offset = np.linalg.solve(_bone(pose, pose.rest[p]), pose.rest[j, :3, 3] - pose.rest[p, :3, 3])
            world[:, j, :3, 3] = world[:, p, :3, 3] + _bone(pose, world[:, p]) @ offset
    return replace(pose, world=world)


def prune_unskinned(pose: SourcePose, params: dict) -> SourcePose:
    """A joint removed as unskinned and not moving: one with no kept joint below it keeps the rotation it
    has in the source relative to its parent, recorded per clip; one above a kept joint comes back at
    its bind, its rest rotation relative to its parent. With ``replayed`` (the clip's own record holds the
    removed joints' translations) every joint with a kept joint above it keeps its source rotation relative
    to its parent, one above a kept joint included, and one with only removed joints above it keeps its source
    world transform. Without it, such a joint has no driven parent to hang on: it rides the kept root, at its
    rest offset from that root, and turns on the removed roots' rest rotation, not the asset's. A removed root
    (``kind`` ``root``) is held at the asset's transform, unless it is replayed and ``roots_held`` (default
    true: an FBX holds the removed roots) is false, as for a GLB, whose writer drives them: it then keeps its
    source world transform. ``params``: ``removed``, ``kind``, ``replayed`` and ``roots_held`` (optional),
    ``source_names`` (optional: the skeleton; a node outside it is not a parent, so the removed roots end where
    the skeleton ends)."""
    kind = dict(zip(params["removed"], params["kind"]))
    skeleton = {str(n) for n in params["source_names"]} if "source_names" in params else set(pose.names)
    above, back = _all_removed_above(pose, params), _replayed(pose, params)
    out = _hold(pose, [n for n, k in kind.items() if k == "root" and n not in back])
    kept_below = [False] * len(pose.names)
    for j, name in enumerate(pose.names):
        a = int(pose.parents[j]) if name not in kind and name in skeleton else -1
        while a >= 0:
            kept_below[a], a = True, int(pose.parents[a])
    kept = [j for j, name in enumerate(pose.names) if name not in kind and name in skeleton and above[j]
            and int(pose.parents[j]) >= 0 and pose.names[int(pose.parents[j])] in skeleton]
    riding = {j: _frame(pose, pose.rest[j]) for j, name in enumerate(pose.names) if kind.get(name) == "root"}
    for j, name in enumerate(pose.names):
        if name in back and above[j]:
            # whole: under a held root its frame relative to its parent is not the source's
            out.world[:, j] = pose.world[:, j]
        elif kind.get(name, "root") != "root":
            p = int(pose.parents[j])
            local = _rest_bind(pose, j, p)
            if p >= 0 and (name in back or not kept_below[j]):
                local = _unframe(pose, pose.world[:, p]) @ _frame(pose, pose.world[:, j])
            if above[j] and len(kept) == 1:
                out.world[:, j, :3, 3] = pose.world[:, kept[0], :3, 3] + pose.rest[j, :3, 3] - pose.rest[kept[0], :3, 3]
            if above[j] and p >= 0:
                riding[j] = riding[p] @ local
            _turn(out, j, riding[j] if j in riding else (_frame(pose, out.world[:, p]) if p >= 0 else np.eye(3)) @ local)
    return out


def drop_still(pose: SourcePose, params: dict) -> SourcePose:
    """A joint that never turned is held at its recorded constant rotation ``q`` (xyzw, relative to rest:
    identity is the rest pose): world ``G_j = G_p B_p^-1 q B_j``, ``B`` the rest world rotations. ``q`` was
    recorded after the rig turn ``T`` (up_axis, then face_rest_axis) conjugated every local rotation, so in
    the source frame it is ``T^T q T``. ``params``: ``names``, ``rotations``, ``turn`` (3x3, ``T``)."""
    turn = np.asarray(params.get("turn", np.eye(3)))
    q = dict(zip(params["names"], turn.T @ Rotation.from_quat(np.asarray(params["rotations"]).reshape(-1, 4)).as_matrix() @ turn))
    out = replace(pose, world=pose.world.copy())
    for j, name in enumerate(pose.names):
        if name in q:
            p = int(pose.parents[j])
            above = _frame(pose, out.world[:, p]) @ _unframe(pose, pose.rest[p]) if p >= 0 else np.eye(3)
            _turn(out, j, above @ q[name] @ _frame(pose, pose.rest[j]))
    return out


def drop_end_sites(pose: SourcePose, params: dict) -> SourcePose:
    """A zero-offset leaf with no rotation of its own leaves the model and changes nothing."""
    return pose


def fold_into_root(pose: SourcePose, params: dict) -> SourcePose:
    """A zero-offset sole child ``c`` of the root ``r`` folds into it. In the rest-relative frame the
    root takes the child's delta from rest (``D_r' = D_c``, ``D = G B^-1``), so ``G_r' = G_c B_c^-1 B_r``; without
    `rest_relative` the root takes ``G_c``. The child's children are unchanged. ``params``: ``names`` (the
    folded joints), ``parents``, ``relative`` (rest_relative is in the chain)."""
    out = replace(pose, world=pose.world.copy())
    for name, parent in zip(params["names"], params["parents"]):
        c, r = pose.names.index(name), pose.names.index(parent)
        turned = _frame(pose, pose.world[:, c])
        _turn(out, r, turned @ _unframe(pose, pose.rest[c]) @ _frame(pose, pose.rest[r]) if params.get("relative") else turned)
    return out


#: A law per lossy stage, keyed by the stage's (or reduction rule's) name.
LAWS: dict[str, Callable[[SourcePose, dict], SourcePose]] = {
    "promote_root": promote_root, "enforce_rigid": enforce_rigid, "prune_unskinned": prune_unskinned,
    "drop_still": drop_still, "drop_end_sites": drop_end_sites, "fold_into_root": fold_into_root,
}


def expected_steps(pose: SourcePose, stages: Sequence[str], params: dict) -> list[tuple[str, SourcePose]] | MissingLaw:
    """``pose`` after each law of ``stages`` in turn, as ``(stage, pose so far)``, or the first stage with
    neither a law nor a lossless declaration. ``enforce_rigid`` goes last of the laws (it rebuilds positions
    from the final rotations); the last step, ``node_scale``, gives every joint not held the asset's node
    scale, as the writer does: its world scale, or under ``local_scale`` its local scale, each joint keeping
    its position and its world orientation (the polar rotation of its frame, a mirrored joint's x axis negated
    first); given ``held`` nodes keep the asset's local transform under their parent throughout."""
    for stage in stages:
        if stage not in LAWS and stage not in LOSSLESS:
            return MissingLaw(stage)
    if "bone_relative" in stages and {"drop_still", "fold_into_root"} & set(stages):
        return MissingLaw("bone_relative with drop_still or fold_into_root (their constants are bone-relative)")
    outside = pose.held
    # nodes no stage drives: at the asset, under their parents as the laws find them...
    if outside:
        pose = _hold(replace(pose, held=()), outside)
    steps, source = [], pose.world
    prune = params.get("prune_unskinned", {})
    removed, back = prune.get("removed", ()), _replayed(pose, prune)
    for stage in [s for s in stages if s != "enforce_rigid"] + [s for s in stages if s == "enforce_rigid"]:
        if stage in LAWS:
            given = params.get(stage, {})
            if stage == "enforce_rigid":
                given = {**given, "source": source, "removed": removed, "back": back}
            pose = LAWS[stage](pose, given)
            steps.append((stage, pose))
    # ...and as the laws left them (a node below a removed leaf)
    if outside:
        pose = _hold(replace(pose, held=tuple(n for n in pose.held if n not in outside)), outside)
    world, at = pose.world.copy(), pose.placed
    depth = [len(_chain(pose.parents, j)) for j in range(len(pose.names))]
    # a local scale sits on its parent's
    for j in sorted(range(len(pose.names)), key=depth.__getitem__):
        p = int(pose.parents[j])
        if pose.names[j] in pose.held:
            # under a parent this loop gave another scale
            if pose.local_scale and p >= 0:
                world[:, j] = world[:, p] @ (np.linalg.inv(at[p]) @ at[j])
            continue
        if not pose.local_scale:
            world[:, j, :3, :3] = _rot(world[:, j]) * _scale(at[j])
            continue
        own, above = (at[j], np.eye(3)) if p < 0 else (np.linalg.inv(at[p]) @ at[j], world[:, p, :3, :3])
        world[:, j, :3, :3] = _scaled(_bone(pose, world[:, j]), above, _scale(own))
        # the asset's mirror, by `_bone`'s x-axis convention; not `np.sign`, which is 0 for a joint flat on one axis
        world[:, j, :3, 0] *= -1.0 if np.linalg.det(at[j, :3, :3]) < 0 else 1.0
    return [*steps, ("node_scale", replace(pose, world=world))]


def _chain(parents: np.ndarray, j: int) -> list[int]:
    """``j``'s ancestors."""
    out, p = [], int(parents[j])
    while p >= 0:
        out, p = [*out, p], int(parents[p])
    return out


def expected_pose(pose: SourcePose, stages: Sequence[str], params: dict) -> SourcePose | MissingLaw:
    """``pose`` with the law of each of ``stages`` applied (the last of `expected_steps`), or the stage
    that has no law."""
    steps = expected_steps(pose, stages, params)
    return steps if isinstance(steps, MissingLaw) else steps[-1][1]
