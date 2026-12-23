"""Canonical alignment: orientation, centring, scale, ground.

The order below is the reference's ``process_anim`` order and is part of the
contract: rotate, centre XZ, scale, ground. Reordering changes the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poseydon.core.animation import Animation, RigidBodyAnimation
from poseydon.core.rotations import (
    euler_to_quat,
    quat_apply,
    quat_between,
    quat_inverse,
    quat_mul,
)
from poseydon.core.skeleton import HML_MEAN_BONE_LENGTH, ResolvedSkeleton

_WORLD_UP = np.array([0.0, 1.0, 0.0])
_TARGET_FORWARD = np.array([0.0, 0.0, 1.0])
_AXES = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


@dataclass(frozen=True)
class AlignmentParams:
    """Skeleton-level alignment constants.

    These are derived ONCE per skeleton -- from its T-pose where the manifest
    names one -- and reused for every clip of that character. The reference does
    the same, and it matters: computing them per clip would ground a flying
    creature onto the floor and destroy the height relationship between a
    crouch and a stand. Only the facing rotation is genuinely per-clip.
    """

    root_xz: np.ndarray
    scale_factor: float
    ground_height: float


def facing_quats(
    positions: np.ndarray,
    facing_indices: tuple[tuple[int, int], ...],
    extra_yaw_deg: float = 0.0,
    target: np.ndarray = _TARGET_FORWARD,
) -> np.ndarray:
    """Per-frame rotation, ``(F, 4)``, taking the character's forward axis onto ``target`` (default +Z, the canonical forward).

    ``across`` is the normalized sum of ``(right - left)`` over the facing pairs; ``forward = cross(world_up, across)``.
    ``extra_yaw_deg`` then turns the result about Y. No facing pairs (a rig with no left and right) gives identity. Raises
    `ValueError` when the forward is undefined in some frame.

    The feature layer needs every frame, because it expresses each frame in that frame's own root frame.
    """
    positions = np.asarray(positions, dtype=np.float64)
    # a rig with no left and right (`facing: null`) is left as it stands
    if not facing_indices:
        return np.tile([0.0, 0.0, 0.0, 1.0], (len(positions), 1))
    across = np.zeros_like(positions[:, 0])
    for right, left in facing_indices:
        across = across + (positions[:, right] - positions[:, left])

    norms = np.linalg.norm(across, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError(
            "facing joints are coincident in at least one frame, so the forward "
            "direction is undefined; check the manifest's facing pairs"
        )
    across = across / norms

    forward = np.cross(np.broadcast_to(_WORLD_UP, across.shape), across)
    forward_norms = np.linalg.norm(forward, axis=-1, keepdims=True)
    if np.any(forward_norms < 1e-8):
        raise ValueError(
            "the across-body axis is parallel to world up in at least one frame, "
            "so the forward direction is undefined; check the manifest's facing pairs"
        )
    forward = forward / forward_norms

    target = np.asarray(target, dtype=np.float64)
    rotations = quat_between(forward, np.broadcast_to(target, forward.shape))
    if extra_yaw_deg:
        yaw = euler_to_quat(np.array([0.0, extra_yaw_deg, 0.0]), "ZYX")
        rotations = quat_mul(np.broadcast_to(yaw, rotations.shape), rotations)
    return rotations


def facing_quat(
    positions: np.ndarray,
    facing_indices: tuple[tuple[int, int], ...],
    extra_yaw_deg: float = 0.0,
) -> np.ndarray:
    """Facing rotation from frame 0 only, as ``(4,)``. Used by alignment."""
    return facing_quats(positions[:1], facing_indices, extra_yaw_deg)[0]


def axis_vector(axis: str) -> np.ndarray:
    """``"+Z"``, ``"Z"``, ``"-x"`` -> a unit vector. A bare name means positive."""
    spec = str(axis).strip().upper()
    name = spec[1:] if spec[:1] in "+-" else spec
    if name not in _AXES:
        raise ValueError(
            f"target axis must be X, Y or Z with an optional sign, got `{axis}`"
        )
    return (-1.0 if spec.startswith("-") else 1.0) * _AXES[name]


def rotate_rig(anim: Animation, rotation: np.ndarray) -> Animation:
    """Turn a whole rig -- motion AND rest geometry -- by ``rotation``.

    ``offsets' = R . offsets``, ``rotations' = R . rotations . R^-1``, ``translations' = R . translations``. Turning the root
    alone (:func:`rotate_to_face_z`) gives the same world motion, but leaves the offsets of a BVH in the old orientation:
    a DCC tool then draws the rest skeleton facing one way and the animation another.

    An identity local rotation stays identity, so a rest-relative representation is preserved.
    """
    inverse = quat_inverse(rotation)
    return type(anim)(
        rotations=quat_mul(quat_mul(rotation, anim.rotations), inverse),
        translations=quat_apply(rotation, anim.translations),
        offsets=quat_apply(rotation, anim.offsets),
        parents=anim.parents,
        names=anim.names,
        fps=anim.fps,
    )


def rotate_to_face_axis(
    anim: Animation,
    facing_indices: tuple[tuple[int, int], ...],
    axis: str = "+Z",
    extra_yaw_deg: float = 0.0,
) -> Animation:
    """Turn a whole rig (:func:`rotate_rig`) so its frame-0 facing direction points along ``axis``.

    ``axis`` is a signed axis name -- ``"+Z"``, ``"Z"``, ``"-X"``, ``"+y"`` -- case-insensitive, with a bare name meaning
    positive. ``"+Y"`` and ``"-Y"`` are not refused: they tip the rig onto its back or face. The one rotation, from frame 0,
    is applied to every frame.

    Use :func:`rotate_to_face_z` when only the pose should turn and ``offsets`` should stay.
    """
    target = axis_vector(axis)

    rotation = facing_quats(
        anim.global_positions()[:1], facing_indices, extra_yaw_deg, target
    )[0]
    return rotate_rig(anim, rotation)


def rotate_to_face_z(anim: Animation, rotation: np.ndarray) -> Animation:
    """Apply a global rotation by composing it onto the root only.

    Leaves ``offsets`` -- the rest geometry -- and every non-root joint's
    local rotation and translation untouched; see :func:`rotate_to_face_axis`
    for the whole-rig form and when each is the right one.
    """
    rotations = anim.rotations.copy()
    rotations[:, 0] = quat_mul(np.broadcast_to(rotation, rotations[:, 0].shape), rotations[:, 0])
    translations = anim.translations.copy()
    translations[:, 0] = quat_apply(rotation, anim.root_pos)
    return type(anim)(
        rotations=rotations,
        translations=translations,
        offsets=anim.offsets,
        parents=anim.parents,
        names=anim.names,
        fps=anim.fps,
    )


def move_xz_to_origin(anim: RigidBodyAnimation) -> tuple[RigidBodyAnimation, np.ndarray]:
    """Translate so the root sits at XZ origin on the first frame."""
    root_xz = anim.root_pos[0] * np.array([1.0, 0.0, 1.0])
    return (
        RigidBodyAnimation.from_root_motion(
            rotations=anim.rotations,
            root_pos=anim.root_pos - root_xz,
            offsets=anim.offsets,
            parents=anim.parents,
            names=anim.names,
            fps=anim.fps,
        ),
        root_xz,
    )


def scale_to_mean_bone_length(anim: RigidBodyAnimation, target: float) -> tuple[RigidBodyAnimation, float]:
    """Uniformly scale so the MEAN bone length equals ``target``."""
    lengths = np.linalg.norm(anim.offsets[1:], axis=-1)
    mean_length = float(lengths.mean())
    if mean_length < 1e-12:
        raise ValueError("skeleton has zero mean bone length; cannot scale")
    factor = target / mean_length
    return (
        RigidBodyAnimation.from_root_motion(
            rotations=anim.rotations,
            root_pos=anim.root_pos * factor,
            offsets=anim.offsets * factor,
            parents=anim.parents,
            names=anim.names,
            fps=anim.fps,
        ),
        factor,
    )


def put_on_ground(anim: RigidBodyAnimation) -> tuple[RigidBodyAnimation, float]:
    """Translate in Y so the lowest joint over the whole clip sits at y = 0."""
    ground_height = float(anim.global_positions()[..., 1].min())
    shift = np.array([0.0, ground_height, 0.0])
    return (
        RigidBodyAnimation.from_root_motion(
            rotations=anim.rotations,
            root_pos=anim.root_pos - shift,
            offsets=anim.offsets,
            parents=anim.parents,
            names=anim.names,
            fps=anim.fps,
        ),
        ground_height,
    )


def compute_alignment_params(
    reference: RigidBodyAnimation,
    resolved: ResolvedSkeleton,
    target_bone_length: float = HML_MEAN_BONE_LENGTH,
) -> AlignmentParams:
    """Derive the skeleton-level constants from a reference clip (the T-pose)."""
    rotation = facing_quat(
        reference.global_positions(),
        resolved.facing_indices,
        resolved.manifest.extra_yaw_deg,
    )
    rotated = rotate_to_face_z(reference, rotation)
    _centred, root_xz = move_xz_to_origin(rotated)
    scaled, factor = scale_to_mean_bone_length(rotated, target_bone_length)
    _grounded, ground_height = put_on_ground(
        RigidBodyAnimation.from_root_motion(
            rotations=scaled.rotations,
            root_pos=scaled.root_pos - root_xz * factor,
            offsets=scaled.offsets,
            parents=scaled.parents,
            names=scaled.names,
            fps=scaled.fps,
        )
    )
    return AlignmentParams(
        root_xz=root_xz, scale_factor=factor, ground_height=ground_height
    )


def align(
    anim: RigidBodyAnimation,
    resolved: ResolvedSkeleton,
    params: AlignmentParams,
) -> RigidBodyAnimation:
    """Rotate to face +Z, then apply the skeleton-level constants.

    Order is contractual: rotate, centre XZ, scale, ground. The rotation is
    recomputed for this clip; everything else comes from ``params``.
    """
    rotation = facing_quat(
        anim.global_positions(),
        resolved.facing_indices,
        resolved.manifest.extra_yaw_deg,
    )
    out = rotate_to_face_z(anim, rotation)
    out = RigidBodyAnimation.from_root_motion(
        rotations=out.rotations,
        root_pos=(out.root_pos - params.root_xz) * params.scale_factor
        - np.array([0.0, params.ground_height, 0.0]),
        offsets=out.offsets * params.scale_factor,
        parents=out.parents,
        names=out.names,
        fps=out.fps,
    )
    return out
