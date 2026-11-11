"""Read a binary glTF (``.glb``) scene: nodes, one animation, skin binds and weights.

`GLB` gives a clip cache (`scripts/build_fbx_cache.py`) what `poseydon.io.fbx.FBX`
gives it, read with numpy alone: node names and parents, the world matrix of every
node at any frame, the world bind of every skin joint and a per-node skin-weight
summary. Everything after the cache is format-blind.

Supported: embedded binary buffers, ``matrix`` or ``TRS`` nodes, ``LINEAR`` and
``STEP`` samplers, any number of skins. Refused by raising: ``CUBICSPLINE`` samplers,
external buffers, sparse accessors. glTF is +Y up, metres, time in seconds; ``fps``
is the rate a clip is sampled at (the format has none).
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


@dataclass(frozen=True)
class Skin:
    """One skinned mesh's weights per node of the file; the fields of `poseydon.io.fbx.Skin`, which
    cannot be imported without the FBX SDK."""

    mesh: str
    n_vertices: int
    max_weight: np.ndarray
    weight_sum: np.ndarray


def take_name(raw: str) -> str:
    """A clip name from an animation name: the take of ``<node>|<take>|<layer>``, without a ``:layer``
    suffix or a ``mixamo.com_`` prefix, non-alphanumerics as ``_`` (UniMate's ``sanitize_action_name``)."""
    parts = raw.split("|")
    name = (parts[1] if len(parts) > 1 else parts[0]).split(":")[0]
    name = re.sub(r"_GLTF_created_\d+$", "", re.sub(r"^mixamo\.com_", "", name))
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")


def _unique(names: list[str]) -> tuple[str, ...]:
    """Node names made unique the way Blender's importer does: ``name.001``, ``name.002`` ..."""
    seen: set[str] = set()
    out = []
    for name in names:
        new, k = name, 0
        while new in seen:
            k += 1
            new = f"{name}.{k:03d}"
        seen.add(new)
        out.append(new)
    return tuple(out)


def _trs(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``(..., 4, 4)`` from translation, xyzw quaternion and scale."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    rot = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(*q.shape[:-1], 3, 3)
    out = np.zeros((*q.shape[:-1], 4, 4))
    out[..., :3, :3] = rot * s[..., None, :]
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def _slerp(a: np.ndarray, b: np.ndarray, u: np.ndarray) -> np.ndarray:
    dot = (a * b).sum(-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot).clip(0.0, 1.0)
    theta = np.arccos(dot)
    near = theta < 1e-6
    sin = np.where(near, 1.0, np.sin(theta))
    wa = np.where(near, 1 - u, np.sin((1 - u) * theta) / sin)
    wb = np.where(near, u, np.sin(u * theta) / sin)
    return wa * a + wb * b


@dataclass
class GLB:
    """One ``.glb`` scene with the animations of one clip selected."""

    path: Path
    doc: dict
    blob: bytes
    animation: tuple[int, ...]
    fps: float = 30.0
    names: tuple[str, ...] = ()
    parents: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    @classmethod
    def read(cls, path: str | Path, animation: int | tuple[int, ...] | None = 0, fps: float = 30.0) -> GLB:
        """``animation``: one index, or several whose channels make one clip (see `takes`), or ``None``."""
        raw = Path(path).read_bytes()
        magic, _, _ = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF":
            raise ValueError(f"{path}: not a binary glTF file")
        doc, blob, at = None, b"", 12
        while at < len(raw):
            size, kind = struct.unpack_from("<I4s", raw, at)
            chunk = raw[at + 8: at + 8 + size]
            if kind == b"JSON":
                doc = json.loads(chunk)
            elif kind == b"BIN\x00":
                blob = chunk
            at += 8 + size
        if doc is None:
            raise ValueError(f"{path}: no JSON chunk")
        if any("uri" in b for b in doc.get("buffers", [])):
            raise ValueError(f"{path}: external or data-URI buffers are not supported")
        nodes = doc.get("nodes", [])
        parents = np.full(len(nodes), -1, dtype=np.int32)
        for j, node in enumerate(nodes):
            parents[node.get("children", [])] = j
        count = len(doc.get("animations", []))
        chosen = () if animation is None or not count else (animation,) if isinstance(animation, int) else tuple(animation)
        if any(not 0 <= a < count for a in chosen):
            raise ValueError(f"{path}: animation {chosen} of {count}")
        # Stripped before made unique: `nub` and `nub ` are two nodes of one Objaverse rig, and a
        # whitespace-delimited BVH (the prepared clips) cannot tell them apart.
        names = _unique([(n.get("name") or "").strip() or f"node_{j}" for j, n in enumerate(nodes)])
        return cls(Path(path), doc, blob, chosen, float(fps), names, parents)

    def close(self) -> None:
        """Nothing is held open; here so a caller can treat every reader alike."""

    @property
    def nodes(self) -> list[dict]:
        return self.doc.get("nodes", [])

    @property
    def animations(self) -> tuple[str, ...]:
        """Animation names in file order (``""`` where the file gives none)."""
        return tuple(a.get("name", "") for a in self.doc.get("animations", []))

    def takes(self) -> dict[str, tuple[int, ...]]:
        """Clip name -> the animations that make it, clips in file order.

        Animations whose `take_name` agree are one clip when no two of them animate the same node: an
        exporter that writes a take as one animation per animated node (``<node>|<take>|<layer>``).
        Where they overlap, each is a clip of its own, numbered ``_00``, ``_01`` ... in file order."""
        groups: dict[str, list[int]] = {}
        for index, name in enumerate(self.animations):
            groups.setdefault(take_name(name) or "action", []).append(index)
        out: dict[str, tuple[int, ...]] = {}
        for name, members in groups.items():
            targets = [{c["target"].get("node") for c in self.doc["animations"][i]["channels"]} for i in members]
            if len(members) == 1 or sum(map(len, targets)) == len(set().union(*targets)):
                out[name] = tuple(members)
            else:
                out.update({f"{name}_{k:02d}": (i,) for k, i in enumerate(members)})
        return out

    def accessor(self, index: int) -> np.ndarray:
        """Accessor ``index`` as ``(count, width)`` floats or ints, normalized ints converted."""
        acc = self.doc["accessors"][index]
        if "sparse" in acc:
            raise ValueError(f"{self.path}: sparse accessors are not supported")
        dtype, width = np.dtype(_DTYPE[acc["componentType"]]), _WIDTH[acc["type"]]
        if "bufferView" not in acc:
            return np.zeros((acc["count"], width), dtype=dtype)
        view = self.doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        size = dtype.itemsize * width
        stride = view.get("byteStride") or size
        if stride == size:
            out = np.frombuffer(self.blob, dtype=dtype, count=acc["count"] * width, offset=start)
        else:
            rows = np.frombuffer(self.blob, dtype=np.uint8, count=stride * (acc["count"] - 1) + size, offset=start)
            index_ = np.arange(acc["count"])[:, None] * stride + np.arange(size)[None]
            out = rows[index_].copy().view(dtype)
        out = out.reshape(acc["count"], width)
        if acc.get("normalized") and dtype.kind in "iu":
            top = float(np.iinfo(dtype).max)
            return np.maximum(out / top, -1.0) if dtype.kind == "i" else out / top
        return out

    def node_types(self) -> tuple[str, ...]:
        """``"eSkeleton"`` for a skin joint, ``"eMesh"`` for a mesh node, else ``""`` (the FBX reader's names)."""
        joints = {j for s in self.doc.get("skins", []) for j in s["joints"]}
        return tuple("eSkeleton" if j in joints else "eMesh" if "mesh" in n else "" for j, n in enumerate(self.nodes))

    def up_axis(self) -> str:
        return "+Y"

    def _rest_trs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.nodes)
        t, q, s = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), np.ones((n, 3))
        for j, node in enumerate(self.nodes):
            if "matrix" in node:
                m = np.array(node["matrix"], dtype=float).reshape(4, 4).T
                t[j], s[j] = m[:3, 3], np.linalg.norm(m[:3, :3], axis=0)
                if np.linalg.det(m[:3, :3]) < 0:
                    s[j, 0] = -s[j, 0]
                q[j] = _quat(m[:3, :3] / np.where(s[j] == 0, 1.0, s[j]))
            else:
                t[j] = node.get("translation", t[j])
                q[j] = node.get("rotation", q[j])
                s[j] = node.get("scale", s[j])
        return t, q, s

    def _channels(self) -> list[tuple[int, str, np.ndarray, np.ndarray, str]]:
        out = []
        for anim in (self.doc["animations"][a] for a in self.animation):
            for channel in anim["channels"]:
                node, path = channel["target"].get("node"), channel["target"]["path"]
                if node is None or path == "weights":
                    continue
                sampler = anim["samplers"][channel["sampler"]]
                mode = sampler.get("interpolation", "LINEAR")
                if mode not in ("LINEAR", "STEP"):
                    raise ValueError(f"{self.path}: {mode} samplers are not supported")
                out.append((node, path, self.accessor(sampler["input"])[:, 0].astype(float),
                            self.accessor(sampler["output"]).astype(float), mode))
        return out

    def key_range(self) -> tuple[float, float]:
        """First and last key time of the animation, in frames at ``fps``; ``(0, 0)`` with no keys."""
        times = [x for _, _, t, _, _ in self._channels() if len(t) for x in (t[0], t[-1])]
        return (min(times) * self.fps, max(times) * self.fps) if times else (0.0, 0.0)

    def local(self, frames: np.ndarray) -> np.ndarray:
        """``(F, N, 4, 4)`` local matrices at ``frames`` (time ``frame / fps``, held outside the keys)."""
        frames = np.asarray(frames, dtype=float)
        t0, q0, s0 = self._rest_trs()
        value = {"translation": np.broadcast_to(t0, (len(frames), *t0.shape)).copy(),
                 "rotation": np.broadcast_to(q0, (len(frames), *q0.shape)).copy(),
                 "scale": np.broadcast_to(s0, (len(frames), *s0.shape)).copy()}
        time = frames / self.fps
        for node, path, keys, values, mode in self._channels():
            if not len(keys):
                continue
            hi = np.searchsorted(keys, time, side="right").clip(1, len(keys) - 1) if len(keys) > 1 else np.zeros(len(time), int)
            lo = (hi - 1).clip(0)
            span = keys[hi] - keys[lo]
            u = np.where(span > 0, (time - keys[lo]) / np.where(span > 0, span, 1.0), 0.0).clip(0.0, 1.0)[:, None]
            if mode == "STEP":
                u = np.floor(u)   # the earlier key until the next one is reached
            if path == "rotation":
                a = values / np.linalg.norm(values, axis=-1, keepdims=True)
                value[path][:, node] = _slerp(a[lo], a[hi], u)
            else:
                value[path][:, node] = values[lo] * (1 - u) + values[hi] * u
        return _trs(value["translation"], value["rotation"], value["scale"])

    def frames(self) -> np.ndarray:
        start, stop = self.key_range()
        return np.arange(int(np.floor(start + 1e-3)), int(np.ceil(stop - 1e-3)) + 1)

    def world(self, frames: np.ndarray | None = None) -> np.ndarray:
        """``(F, N, 4, 4)`` world matrices of every node."""
        local = self.local(self.frames() if frames is None else frames)
        out, done = np.empty_like(local), np.zeros(len(self.nodes), dtype=bool)

        def solve(j: int) -> None:
            if done[j]:
                return
            p = int(self.parents[j])
            if p < 0:
                out[:, j] = local[:, j]
            else:
                solve(p)
                out[:, j] = out[:, p] @ local[:, j]
            done[j] = True

        for j in range(len(self.nodes)):
            solve(j)
        return out

    def bind_matrices(self) -> np.ndarray:
        """``(N, 4, 4)`` world bind per node, NaN for a node no skin names: the skin's bind pose at the
        size the clip plays at.

        A skin stores each joint's inverse bind in its own skin space, which the format does not place
        in the scene, and a clip may play every node at another scale than the file's static pose (a
        constant ``scale`` channel of 0.01 on the root). So the bind is rebuilt down each joint tree:
        a joint's translation and rotation relative to its parent come from the inverse binds, its
        scale from the clip's first frame, and the tree's root joint sits on its parent as the clip's
        first frame has it, with its own static translation and rotation. Bone lengths then are the
        clip's, which is what a rest pose shared with the clip needs."""
        out = np.full((len(self.nodes), 4, 4), np.nan)
        first = self.frames()[:1] if self.animation else np.zeros(1)
        played, world = self.local(first)[0], self.world(first)[0]
        scale = np.linalg.norm(played[:, :3, :3], axis=-2)
        t0, q0, _ = self._rest_trs()
        inverse: dict[int, np.ndarray] = {}
        for skin in self.doc.get("skins", []):
            joints = skin["joints"]
            if "inverseBindMatrices" in skin:
                matrices = self.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
            else:
                matrices = np.tile(np.eye(4), (len(joints), 1, 1))
            for joint, matrix in zip(joints, matrices):
                inverse.setdefault(joint, matrix)

        def solve(j: int) -> np.ndarray:
            if not np.isnan(out[j, 0, 0]):
                return out[j]
            p = int(self.parents[j])
            if p in inverse:
                local = inverse[p] @ np.linalg.inv(inverse[j])
                linear = local[:3, :3] / np.linalg.norm(local[:3, :3], axis=0)
                out[j] = solve(p) @ _trs(local[:3, 3], _quat(linear), scale[j])
            else:
                out[j] = (world[p] if p >= 0 else np.eye(4)) @ _trs(t0[j], q0[j], scale[j])
            return out[j]

        for joint in inverse:
            solve(joint)
        return out

    def skins(self) -> list[Skin]:
        """Every skinned mesh node's per-node weight summary (see `Skin`)."""
        out, n = [], len(self.nodes)
        for j, node in enumerate(self.nodes):
            if "mesh" not in node or "skin" not in node:
                continue
            joints = np.array(self.doc["skins"][node["skin"]]["joints"])
            top, total, vertices = np.zeros(n), np.zeros(n), 0
            for primitive in self.doc["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                if "POSITION" in attributes:
                    vertices += self.doc["accessors"][attributes["POSITION"]]["count"]
                k = 0
                while f"JOINTS_{k}" in attributes and f"WEIGHTS_{k}" in attributes:
                    index = self.accessor(attributes[f"JOINTS_{k}"]).astype(int)
                    weight = self.accessor(attributes[f"WEIGHTS_{k}"]).astype(float)
                    at = joints[index.ravel()]
                    np.maximum.at(top, at, weight.ravel())
                    np.add.at(total, at, weight.ravel())
                    k += 1
            out.append(Skin(self.names[j], vertices, top, total))
        return out


def _quat(m: np.ndarray) -> np.ndarray:
    """xyzw quaternion of a rotation matrix."""
    return Rotation.from_matrix(m).as_quat()
