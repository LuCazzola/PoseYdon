"""Read and write a binary glTF (``.glb``) scene: nodes, one animation, meshes, skin binds and weights.

`GLB` gives a clip cache (`scripts/build_fbx_cache.py`) what `poseydon.io.fbx.FBX`
gives it, read with numpy alone: node names and parents, the world matrix of every
node at any frame, the world bind of every skin joint and a per-node skin-weight
summary. Everything after the cache is format-blind. `GLB.from_animation` writes a
clip back onto a rig's own file, as `FBX.from_animation` does. `GLB.skin_data` and
`GLB.inventory` give the motion verifier (`tools/verify`) what the FBX reader's do.

Supported: embedded binary buffers, ``matrix`` or ``TRS`` nodes, ``LINEAR`` and
``STEP`` samplers, any number of skins. Refused by raising: ``CUBICSPLINE`` samplers,
external buffers, sparse accessors (read), a second buffer (write). A Draco or meshopt
compressed mesh is named by `GLB.inventory` and read without its vertices. glTF is +Y up, metres, time in seconds; ``fps``
is the rate a clip is sampled at (the format has none).
"""

from __future__ import annotations

import copy
import json
import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from poseydon.core.animation import Animation
from poseydon.core.rotations import rotation_part
from poseydon.io.scene import Inventory, Skin, SkinData

_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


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

    def is_skeleton(self, index: int) -> bool:
        """The node is a joint of some skin."""
        return any(index in skin["joints"] for skin in self.doc.get("skins", []))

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
                # the earlier key until the next one is reached
                u = np.floor(u)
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

    def bind_or_first(self) -> np.ndarray:
        """``(N, 4, 4)`` `bind_matrices`, the first frame's world where a node has no bind."""
        bind = self.bind_matrices()
        missing = np.isnan(bind).any(axis=(-2, -1))
        if missing.any():
            bind[missing] = self.world(self.frames()[:1])[0][missing]
        return bind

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

    def _primitives(self, node: dict) -> list[dict]:
        return self.doc["meshes"][node["mesh"]]["primitives"]

    def _compression(self, primitive: dict) -> str | None:
        """The compression that hides ``primitive``'s vertices from this reader."""
        if "KHR_draco_mesh_compression" in primitive.get("extensions", {}):
            return "Draco compression"
        read = [self.doc["accessors"][i] for i in (*primitive["attributes"].values(), primitive.get("indices")) if i is not None]
        views = [self.doc["bufferViews"][a["bufferView"]] for a in read if "bufferView" in a]
        return "meshopt compression" if any("EXT_meshopt_compression" in v.get("extensions", {}) for v in views) else None

    def _count(self, primitive: dict) -> tuple[int, int]:
        """``primitive``'s vertices and triangles, from the accessors' counts alone."""
        position = primitive["attributes"].get("POSITION")
        vertices = 0 if position is None else self.doc["accessors"][position]["count"]
        corners = self.doc["accessors"][primitive["indices"]]["count"] if "indices" in primitive else vertices
        return vertices, corners // 3 if vertices and primitive.get("mode", 4) == 4 else 0

    def skin_data(self) -> list[SkinData]:
        """Every skinned mesh node read whole (see `SkinData`), in skin space: glTF ignores the mesh node's own
        transform. A mesh with a compressed primitive keeps its name alone: no points, faces or links."""
        out = []
        for j, node in enumerate(self.nodes):
            if "mesh" not in node or "skin" not in node:
                continue
            skin, primitives = self.doc["skins"][node["skin"]], self._primitives(node)
            if any(self._compression(p) for p in primitives):
                none = np.zeros((0, 4, 4))
                out.append(SkinData(self.names[j], np.zeros((0, 3)), np.zeros((0, 3), dtype=int), (), none, none, (), ()))
                continue
            points, faces, rows, base = [np.zeros((0, 3))], [np.zeros((0, 3), dtype=int)], [np.zeros((0, 3))], 0
            for primitive in primitives:
                attributes, (count, triangles) = primitive["attributes"], self._count(primitive)
                if not count:
                    continue
                points.append(self.accessor(attributes["POSITION"]).astype(float))
                if triangles:
                    corners = self.accessor(primitive["indices"])[:, 0].astype(int) if "indices" in primitive else np.arange(count)
                    faces.append(corners[: 3 * triangles].reshape(-1, 3) + base)
                k = 0
                while f"JOINTS_{k}" in attributes and f"WEIGHTS_{k}" in attributes:
                    joint = self.accessor(attributes[f"JOINTS_{k}"]).astype(int)
                    weight = self.accessor(attributes[f"WEIGHTS_{k}"]).astype(float)
                    at = np.broadcast_to(np.arange(count)[:, None] + base, joint.shape)
                    rows.append(np.stack([joint.ravel(), at.ravel(), weight.ravel()], axis=1)[weight.ravel() != 0])
                    k += 1
                base += count
            row = np.concatenate(rows)
            row = row[np.argsort(row[:, 0], kind="stable")]
            cut = np.searchsorted(row[:, 0], np.arange(len(skin["joints"]) + 1))
            parts = [row[a:b] for a, b in zip(cut[:-1], cut[1:])]
            out.append(SkinData(self.names[j], np.concatenate(points), np.concatenate(faces),
                                tuple(self.names[i] for i in skin["joints"]), self._link_bind(skin),
                                np.tile(np.eye(4), (len(skin["joints"]), 1, 1)),
                                tuple(p[:, 1].astype(int) for p in parts), tuple(p[:, 2] for p in parts)))
        return out

    def _link_bind(self, skin: dict) -> np.ndarray:
        """``(C, 4, 4)``: each joint's bind in ``skin``'s own space, NaN where its inverse bind is singular."""
        out = np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
        if "inverseBindMatrices" in skin:
            inverse = self.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
            for c, matrix in enumerate(inverse[: len(out)]):
                try:
                    out[c] = np.linalg.inv(matrix)
                except np.linalg.LinAlgError:
                    out[c] = np.nan
        return out

    def inventory(self) -> Inventory:
        """What the file holds (see `Inventory`)."""
        meshes, unweighted, clusters, unsupported = {}, {}, {}, []
        skinned = {s.mesh: s for s in self.skin_data()}
        for j, node in enumerate(self.nodes):
            if "mesh" not in node:
                continue
            name, primitives = self.names[j], self._primitives(node)
            counts = [self._count(p) for p in primitives]
            meshes[name] = (sum(c[0] for c in counts), sum(c[1] for c in counts), name in skinned)
            for primitive in primitives:
                mode = primitive.get("mode", 4)
                found = ("blend shapes" if primitive.get("targets") else None,
                         f"primitive mode {mode}" if mode != 4 else None, self._compression(primitive))
                unsupported += [f"{name}: {what}" for what in found if what]
            if name in skinned:
                skin = skinned[name]
                weighed = np.unique(np.concatenate([np.zeros(0, dtype=int), *skin.indices]))
                unweighted[name] = len(skin.points) - len(weighed)
                clusters[name] = tuple(self.names[i] for i in self.doc["skins"][node["skin"]]["joints"])
        images = []
        for i, image in enumerate(self.doc.get("images", [])):
            size = self.doc["bufferViews"][image["bufferView"]]["byteLength"] if "bufferView" in image else 0
            images.append(f"{image.get('name') or f'image_{i}'} ({size} bytes)")
        frames = self.frames()
        return Inventory(
            self.names, tuple(int(p) for p in self.parents), meshes, unweighted, clusters,
            tuple(m.get("name", "") for m in self.doc.get("materials", [])), tuple(sorted(images)),
            100.0, self.up_axis(), self.fps, (int(frames[0]), int(frames[-1])), tuple(dict.fromkeys(unsupported)),
        )

    @classmethod
    def from_animation(cls, anim: Animation, asset: str | Path, space: np.ndarray | None = None,
                       fixed: tuple[str, ...] = ()) -> GLB:
        """``anim`` on ``asset``, `FBX.from_animation`'s contract: its nodes, mesh, skin and materials,
        each joint driving the node of its name (`names`), except those in ``fixed``, which keep the
        asset's own local transform, as every other node does. A driven node keeps the asset's local scale
        on its first frame, as glTF's own clips do, and its local rotation is solved to give the clip's world
        rotation exactly (`_solve_rotation`); ``space`` moves the whole scene. Every animation of the asset is replaced by one,
        keyed on every frame (``LINEAR``, time ``frame / anim.fps``); morph-weight motion is dropped. The
        asset's animations are read as one clip, so it should hold one (``rest.glb`` holds the rest clip's)."""
        scene = cls.read(asset, animation=None)
        scene = replace(scene, animation=tuple(range(len(scene.animations))))
        driven = {scene.names.index(n): anim.names.index(n) for n in anim.names if n in scene.names and n not in fixed}
        if not driven:
            raise ValueError(f"{asset}: no node shares a name with the clip's joints")
        moved, space = space is not None, np.eye(4) if space is None else space
        first = scene.world(scene.frames()[:1])[0]
        positions, rotations = anim.global_transforms()
        animated = {c["target"].get("node") for a in scene.doc.get("animations", []) for c in a["channels"]}

        depth = np.zeros(len(scene.nodes), dtype=int)
        for j in range(len(scene.nodes)):
            p = int(scene.parents[j])
            while p >= 0:
                depth[j], p = depth[j] + 1, int(scene.parents[p])
        world = np.empty((anim.n_frames, len(scene.nodes), 4, 4))
        doc, arrays, channels = copy.deepcopy(scene.doc), [np.arange(anim.n_frames, dtype=np.float32) / anim.fps], []
        for j in np.argsort(depth, kind="stable"):
            p = int(scene.parents[j])
            above = np.eye(4) if p < 0 else world[:, p]
            local = space @ first[j] if p < 0 else np.linalg.inv(first[p]) @ first[j]
            if j in driven:
                k = driven[j]
                aim = space[:3, :3] @ Rotation.from_quat(rotations[:, k]).as_matrix()
                where = (space @ np.append(positions[:, k], np.ones((anim.n_frames, 1)), axis=1)[..., None])[..., 0]
                # the asset's local scale; the world turn is solved under it
                sc = _decompose(local[None])[2]
                mirror = mirror_signs(first[j, :3, :3])
                q = Rotation.from_matrix(_solve_rotation(above[:, :3, :3], rotation_part(aim), sc[0] * mirror)).as_quat()
                t = (np.linalg.inv(above) @ where[..., None])[:, :3, 0]
                world[:, j] = above @ _trs(t, q, np.broadcast_to(sc[0], t.shape))
                # no long-way slerp
                q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0))[:, None]
                channels += [(int(j), "translation", t), (int(j), "rotation", q)]
            else:
                world[:, j] = above @ local
                if j not in animated and (p >= 0 or not moved):
                    # its own transform already
                    continue
                t, q, sc = _decompose(local[None])
            node = doc["nodes"][j]
            # an animated node must be TRS
            node.pop("matrix", None)
            node.update(translation=t[0].tolist(), rotation=q[0].tolist(), scale=sc[0].tolist())
        arrays += [v.astype(np.float32) for _, _, v in channels]

        _set_animations(doc, [])
        blob, start = bytearray(scene.blob), len(doc.setdefault("accessors", []))
        for a in arrays:
            blob += b"\0" * (-len(blob) % 4)
            doc.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
            accessor = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(a),
                        "type": "SCALAR" if a.ndim == 1 else {3: "VEC3", 4: "VEC4"}[a.shape[1]]}
            # the spec requires an input's bounds
            if a.ndim == 1:
                accessor.update(min=[float(a.min())], max=[float(a.max())])
            doc["accessors"].append(accessor)
            blob += a.tobytes()
        doc["buffers"] = [{**(doc.get("buffers") or [{}])[0], "byteLength": len(blob)}]
        doc["animations"] = [{"name": "Take 001",
                              "samplers": [{"input": start, "output": start + 1 + i} for i in range(len(channels))],
                              "channels": [{"sampler": i, "target": {"node": j, "path": path}}
                                           for i, (j, path, _) in enumerate(channels)]}]
        return replace(scene, doc=doc, blob=bytes(blob), animation=(0,), fps=float(anim.fps))

    def selected(self) -> GLB:
        """This scene with only its selected animations (a rig's rest asset: its rest clip)."""
        doc = copy.deepcopy(self.doc)
        _set_animations(doc, [doc["animations"][a] for a in self.animation])
        return replace(self, doc=doc, animation=tuple(range(len(self.animation))))

    def write(self, path: str | Path) -> None:
        """Write the scene as one ``.glb``, without the bytes nothing points at any more."""
        if len(self.doc.get("buffers", [])) > 1:
            raise ValueError(f"{self.path}: a second buffer (EXT_meshopt_compression's fallback) is not supported")
        doc = copy.deepcopy(self.doc)
        views, blob, index = [], bytearray(), {}
        for old in sorted(set(_refs(doc))):
            view = doc["bufferViews"][old]
            at = view.get("byteOffset", 0)
            # an accessor's alignment holds against its view's offset mod 4
            blob += b"\0" * ((at - len(blob)) % 4)
            index[old] = len(views)
            views.append({**view, "byteOffset": len(blob)})
            blob += self.blob[at: at + view["byteLength"]]
        _refs(doc, index)
        doc["bufferViews"] = views
        if doc.get("buffers"):
            doc["buffers"] = [{**doc["buffers"][0], "byteLength": len(blob)}]
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        blob += b"\0" * (-len(blob) % 4)
        body = struct.pack("<I4s", len(text), b"JSON") + text + (struct.pack("<I4s", len(blob), b"BIN\0") + blob if blob else b"")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


def _set_animations(doc: dict, keep: list[dict]) -> None:
    """``doc``'s animations become ``keep``; an accessor only a dropped one read loses its bytes
    (`GLB.write` then leaves them out), its index kept so nothing else is renumbered."""
    read = {s[k] for a in keep for s in a["samplers"] for k in ("input", "output")}
    for mesh in doc.get("meshes", []):
        for primitive in mesh["primitives"]:
            read |= set(primitive.get("attributes", {}).values()) | {primitive.get("indices")}
            read |= {i for target in primitive.get("targets", []) for i in target.values()}
    read |= {skin.get("inverseBindMatrices") for skin in doc.get("skins", [])}
    for animation in doc.get("animations", []):
        for sampler in animation["samplers"]:
            for k in ("input", "output"):
                if sampler[k] not in read:
                    accessor = doc["accessors"][sampler[k]]
                    accessor.pop("bufferView", None)
                    accessor.pop("byteOffset", None)
    doc["animations"] = keep
    if not keep:
        doc.pop("animations")


def _refs(node, index: dict[int, int] | None = None) -> list[int]:
    """Every ``bufferView`` index in ``node``; with ``index``, each renumbered through it in place."""
    out = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "bufferView" and isinstance(value, int):
                out.append(value)
                if index is not None:
                    node[key] = index[value]
            elif key != "bufferViews":
                out += _refs(value, index)
    elif isinstance(node, list):
        for value in node:
            out += _refs(value, index)
    return out


def mirror_signs(world: np.ndarray) -> np.ndarray:
    """``(3,)`` column signs that make a node's world linear part proper, `unmirrored`'s convention
    (the x column for a mirrored node), which is how the clip cache read the node's rotation."""
    return np.array([-1.0 if np.linalg.det(world) < 0 else 1.0, 1.0, 1.0])


def _solve_rotation(parent: np.ndarray, aim: np.ndarray, columns: np.ndarray, steps: int = 12) -> np.ndarray:
    """``(F, 3, 3)`` local rotations R with ``rotation_part(parent @ R @ diag(columns)) == aim``, ``columns``
    the local scale times `mirror_signs` (a proper matrix, so the target is unambiguous): a child's world
    turn under a non-uniformly scaled parent, whose world carries a shear no TRS node holds. Newton steps on
    the world error, Jacobian by finite differences: a parent scaled 20 times more along one axis converges."""
    local = rotation_part(np.linalg.inv(parent) @ aim / columns)

    def error(r: np.ndarray) -> np.ndarray:
        return Rotation.from_matrix(aim.transpose(0, 2, 1) @ rotation_part(parent @ r * columns)).as_rotvec()

    for _ in range(steps):
        now = error(local)
        if np.abs(now).max() < 1e-12:
            break
        jac = np.stack([(error(Rotation.from_rotvec(np.eye(3)[i] * 1e-7).as_matrix() @ local) - now) / 1e-7
                        for i in range(3)], axis=-1)
        local = Rotation.from_rotvec(np.linalg.solve(jac, -now[..., None])[..., 0]).as_matrix() @ local
    return local


def _decompose(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(..., 4, 4)`` to translation, xyzw quaternion and scale (a mirror as a negative x scale), the
    inverse of `_trs`; a sheared linear part keeps its nearest rotation."""
    s = np.linalg.norm(m[..., :3, :3], axis=-2)
    s[..., 0] *= np.where(np.linalg.det(m[..., :3, :3]) < 0, -1.0, 1.0)
    linear = rotation_part(m[..., :3, :3] / np.where(s == 0, 1.0, s)[..., None, :])
    return m[..., :3, 3].copy(), Rotation.from_matrix(linear.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:-2], 4), s


def _quat(m: np.ndarray) -> np.ndarray:
    """xyzw quaternion of a rotation matrix."""
    return Rotation.from_matrix(m).as_quat()
