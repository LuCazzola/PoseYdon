"""What a scene reader returns about a file's meshes: the types `poseydon.io.fbx.FBX` and
`poseydon.io.gltf.GLB` share. It needs no FBX SDK, so neither does code that takes either reader."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Skin:
    """One skinned mesh's weights, per node of the file.

    ``max_weight`` and ``weight_sum`` are ``(N,)`` over every node: the largest
    single weight and the summed weight a node's cluster gives its vertices
    (0 for a node with no cluster). Enough to tell a bone that moves the mesh
    from one that is only a bind-time joint, without keeping per-vertex weights.
    """

    mesh: str
    n_vertices: int
    max_weight: np.ndarray
    weight_sum: np.ndarray


@dataclass(frozen=True)
class SkinData:
    """One skinned mesh read whole: the mesh, and per cluster (an FBX skin cluster, a
    glTF skin joint) its link, bind matrices and weights, enough to skin it without the file.

    ``points`` keeps every vertex (indices match the file's), ``faces``
    are the polygons fanned into triangles, ``link_bind`` and ``mesh_bind`` are
    ``(C, 4, 4)`` column-vector matrices, ``indices``/``weights`` one array per cluster.
    A GLB's are in its own skin space: ``link_bind`` inverts the file's inverse binds
    (NaN where one is singular) and ``mesh_bind`` is the identity.
    """

    mesh: str
    points: np.ndarray
    faces: np.ndarray
    links: tuple[str, ...]
    link_bind: np.ndarray
    mesh_bind: np.ndarray
    indices: tuple[np.ndarray, ...]
    weights: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Inventory:
    """What a file holds, read without evaluating any animation: enough to tell
    two files of one rig apart (a lost mesh, cluster, material or texture).

    ``meshes`` maps a mesh node to ``(vertices, polygons, skinned)``;
    ``unweighted`` a skinned mesh to its vertices no cluster weighs;
    ``clusters`` a skinned mesh to its cluster links. ``unsupported`` names what
    `SkinData` does not model (one sentence each), so a mesh check
    can decline rather than compute a wrong number. ``frames`` is the first and last
    key, not an FBX's time span, which can end a key early on a vendor file.

    glTF fixes or lacks some of these. For a GLB ``unit_cm`` is 100 (metres), ``up_axis`` ``"+Y"``,
    ``textures`` the image names with their sizes, and ``fps`` the rate the reader samples at.
    """

    nodes: tuple[str, ...]
    parents: tuple[int, ...]
    meshes: dict[str, tuple[int, int, bool]]
    unweighted: dict[str, int]
    clusters: dict[str, tuple[str, ...]]
    materials: tuple[str, ...]
    textures: tuple[str, ...]
    unit_cm: float
    up_axis: str
    fps: float
    frames: tuple[int, int]
    unsupported: tuple[str, ...]
