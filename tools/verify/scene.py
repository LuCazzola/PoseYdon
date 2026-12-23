"""One way to open an FBX and a GLB scene: everything in `tools/verify` reads and writes files through here.

An FBX goes through the Autodesk SDK (imported only when an FBX is opened), a GLB through `poseydon.io.gltf`,
which needs nothing. That reader also serves the writer, so a mistake common to both is for C6 (Blender) to show."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from poseydon.io.gltf import GLB

if TYPE_CHECKING:
    from poseydon.io.fbx import FBX


class Take(NamedTuple):
    """A clip in a file: ``animation`` names the animations of a GLB that make it (None: the file's only clip)."""

    path: Path
    animation: tuple[int, ...] | None = None


class SeveralClips(ValueError):
    """A GLB holds several clips and nothing says which one is meant."""


def is_glb(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".glb"


def _only_clip(scene: GLB) -> tuple[int, ...]:
    takes = scene.takes()
    if len(takes) > 1:
        raise SeveralClips(f"{scene.path}: the file holds {len(takes)} clips ({', '.join(list(takes)[:8])}), and none is named")
    return tuple(range(len(scene.animations)))


def take_animations(path: Path) -> tuple[int, ...]:
    """The animations of a file that holds one clip: an FBX's first take, else every animation of the GLB."""
    return _only_clip(GLB.read(path, animation=None)) if is_glb(path) else (0,)


def asset_take(path: Path) -> Take:
    """A rig's rest asset, one clip by construction, whatever its animations are called."""
    return Take(path, tuple(range(len(GLB.read(path, animation=None).animations)))) if is_glb(path) else Take(path)


def open_scene(file: Path | Take) -> FBX | GLB:
    """The scene of ``file``, a GLB sampled at 30 fps, the rate the pipeline reads GLB sources at."""
    path, animation = file if isinstance(file, Take) else Take(file)
    if is_glb(path):
        if animation is not None:
            return GLB.read(path, animation=animation)
        scene = GLB.read(path, animation=None)
        return replace(scene, animation=_only_clip(scene))
    from poseydon.io.fbx import FBX  # noqa: PLC0415 - the SDK loads only when a file is an FBX

    return FBX.read(path)


def frame_numbers(scene: FBX | GLB) -> np.ndarray:
    """Every frame number of the scene's clip."""
    if isinstance(scene, GLB):
        return scene.frames()
    # not `frames()`: a vendor file's time span can end a key early
    first, last = scene.key_range()
    return np.arange(round(first), round(last) + 1)


def parents_first(parents: np.ndarray) -> np.ndarray:
    """An order of the nodes with each parent before its children: the file's own where that holds already."""
    parents = np.asarray(parents, dtype=int)
    if (parents < np.arange(len(parents))).all():
        return np.arange(len(parents))
    depth = np.zeros(len(parents), dtype=int)
    for j in range(len(parents)):
        p = parents[j]
        while p >= 0:
            depth[j], p = depth[j] + 1, parents[p]
    return np.argsort(depth, kind="stable")


def write_scene(anim, asset: Path, path: Path, space: np.ndarray | None = None, fixed: tuple[str, ...] = (),
                embed_textures: bool = True) -> None:
    """``anim`` on the rig's rest asset, written to ``path`` in the asset's format (a GLB always holds its textures)."""
    if is_glb(asset):
        GLB.from_animation(anim, asset, space, fixed).write(path)
        return
    from poseydon.io.fbx import FBX  # noqa: PLC0415 - the SDK loads only when a file is an FBX

    FBX.from_animation(anim, asset, space, fixed).write(path, embed_textures=embed_textures)
