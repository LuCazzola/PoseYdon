"""The GLB reader against a file built here from known numbers."""

from __future__ import annotations

import json
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from poseydon.io.gltf import GLB


def _glb(path, doc: dict, arrays: list[np.ndarray]) -> None:
    """Write ``doc`` with ``arrays`` as accessors 0.., one buffer view each."""
    blob, views, accessors = b"", [], []
    for a in arrays:
        a = np.ascontiguousarray(a)
        kind = {1: "SCALAR", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[1 if a.ndim == 1 else a.shape[1]]
        component = {np.dtype("float32"): 5126, np.dtype("uint16"): 5123}[a.dtype]
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(a), "type": kind})
        blob += a.tobytes() + b"\0" * (-a.nbytes % 4)
    doc = {"asset": {"version": "2.0"}, **doc, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
                     + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def test_reader_gives_world_bind_takes_and_skin(tmp_path):
    """One file with the things Objaverse assets do: a scaled node above the skeleton, inverse binds kept in
    an unscaled skin space, a clip that plays the root at another scale than the static pose, one take split
    over two per-node animations (LINEAR and STEP), two same-named animations of the same node, two node names that differ by a trailing space, and a
    skin on two meshes."""
    turn = Rotation.from_euler("z", 90, degrees=True).as_quat().astype(np.float32)
    ident = np.array([0, 0, 0, 1], dtype=np.float32)
    nodes = [
        {"name": "Armature", "scale": [0.01, 0.01, 0.01], "children": [1, 4, 5]},
        {"name": "hip", "translation": [0, 100, 0], "children": [2]},
        {"name": "nub", "translation": [0, 50, 0], "children": [3]},
        {"name": "nub ", "translation": [0, 25, 0]},
        {"name": "body", "mesh": 0, "skin": 0},
        {"name": "eye", "mesh": 1, "skin": 0},
    ]
    # skin space: joints stacked along +Y at 0, 50, 75, no scale, away from where the scene puts them
    inverse = np.stack([np.eye(4), np.eye(4), np.eye(4)]).astype(np.float32)
    inverse[1, 1, 3], inverse[2, 1, 3] = -50, -75
    arrays = [
        inverse.transpose(0, 2, 1).reshape(3, 16),                                 # 0 inverse binds, column-major
        np.array([0, 1], dtype=np.float32),                                         # 1 key times: frames 0 and 30
        np.stack([ident, turn]),                                                    # 2 nub: quarter turn about Z
        np.array([[2, 2, 2], [2, 2, 2]], dtype=np.float32),                         # 3 hip: played at scale 2
        np.array([[0, 100, 0], [10, 100, 0]], dtype=np.float32),                    # 4 hip translation, STEP
        np.zeros((3, 3), dtype=np.float32),                                         # 5 body positions
        np.array([[0, 1, 0, 0]] * 3, dtype=np.uint16),                              # 6 body joints: hip, nub
        np.array([[0.75, 0.25, 0, 0]] * 3, dtype=np.float32),                       # 7 body weights
        np.zeros((2, 3), dtype=np.float32),                                         # 8 eye positions
        np.array([[2, 0, 0, 0]] * 2, dtype=np.uint16),                              # 9 eye joints: the last one
        np.array([[1, 0, 0, 0]] * 2, dtype=np.float32),                             # 10 eye weights
    ]
    doc = {
        "scenes": [{"nodes": [0]}], "nodes": nodes,
        "skins": [{"joints": [1, 2, 3], "inverseBindMatrices": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 5, "JOINTS_0": 6, "WEIGHTS_0": 7}}]},
                   {"primitives": [{"attributes": {"POSITION": 8, "JOINTS_0": 9, "WEIGHTS_0": 10}}]}],
        "animations": [
            {"name": "nub|Walk Cycle|Base", "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}],
             "samplers": [{"input": 1, "output": 2}]},
            {"name": "hip|Walk Cycle|Base",
             "channels": [{"sampler": 0, "target": {"node": 1, "path": "scale"}}, {"sampler": 1, "target": {"node": 1, "path": "translation"}}],
             "samplers": [{"input": 1, "output": 3}, {"input": 1, "output": 4, "interpolation": "STEP"}]},
            {"name": "a|Idle", "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}], "samplers": [{"input": 1, "output": 2}]},
            {"name": "b|Idle", "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}], "samplers": [{"input": 1, "output": 2}]},
        ],
    }
    path = tmp_path / "rig.glb"
    _glb(path, doc, arrays)

    # same take on different nodes: one clip; same take on the same node: two clips
    assert GLB.read(path, animation=None).takes() == {"Walk_Cycle": (0, 1), "Idle_00": (2,), "Idle_01": (3,)}
    glb = GLB.read(path, animation=(0, 1))
    assert glb.names[2:4] == ("nub", "nub.001") and glb.node_types()[:5] == ("", "eSkeleton", "eSkeleton", "eSkeleton", "eMesh")
    assert glb.key_range() == (0.0, 30.0) and len(glb.frames()) == 31

    world = glb.world(np.array([0, 15, 30]))[..., :3, 3]
    # hip: 0.01 x (0, 100, 0); STEP holds x = 0 until the last key. nub: 0.01 x 2 x 50 above the hip.
    assert np.allclose(world[:, 1], [[0, 1, 0], [0, 1, 0], [0.1, 1, 0]], atol=1e-6)
    assert np.allclose(world[:, 2], [[0, 2, 0], [0, 2, 0], [0.1, 2, 0]], atol=1e-6)
    # the last joint swings with nub: 0.01 x 2 x 25 = 0.5 along +Y, then 45 degrees, then along -X
    assert np.allclose(world[:, 3], [[0, 2.5, 0], [-0.5 * np.sqrt(0.5), 2 + 0.5 * np.sqrt(0.5), 0], [0.1 - 0.5, 2, 0]], atol=1e-6)

    # the bind is the skin's pose at the size the clip plays at, where the scene puts the root: frame 0 here
    bind = glb.bind_matrices()
    assert np.isnan(bind[0]).all() and np.allclose(bind[1:4, :3, 3], world[0, 1:4], atol=1e-6)

    body, eye = glb.skins()
    assert (body.mesh, body.n_vertices, eye.n_vertices) == ("body", 3, 2)
    assert np.allclose(body.max_weight[1:4], [0.75, 0.25, 0]) and np.allclose(body.weight_sum[1:4], [2.25, 0.75, 0])
    assert np.allclose(eye.max_weight[1:4], [0, 0, 1])
