"""A second synthetic corpus: skinned GLB rigs built here byte by byte, without
`poseydon.io`, and taken through Objaverse's recipe with Truebones' reduction (`configs/data/synthetic_glb.yaml`).

It is one small rig and one walk, plus variations. Each variation gives the rig
(`RIGS`) or the clip (`TAKES`) one property real assets have: `seen` names it and
`expect` says what the pipeline must make of it (kept, cut, or dropped by which
filter). `REMOVED` (with a rig's own `rail`) is the same for the joints no vertex follows, `REDUCED` for the joints the reduction removes.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

NAME = "synthetic_glb"
RAW = Path("data/_raw") / NAME
ROOT = Path("data") / NAME
FPS = 30
UNIT = 0.01
STAGES = ("scripts/build_fbx_cache.py", "tools/build_rest_fbx.py", "scripts/process_dataset_truebones.py", "scripts/build_features.py")
OCTAHEDRON = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
FACES = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.uint16)


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str | None
    offset: tuple[float, float, float]
    bind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    skinned: bool = True
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Take:
    """The walk with one variation. ``expect`` is the frames the index must hold (give or take ``slack``),
    or the filter that must drop it. ``unskinned`` (degrees) moves the joints no vertex follows: the root
    turns that far and travels, a pass-through (a root under another root too) holds that far off its bind and
    slides along its bone, a leaf off its parent's origin turns and slides.
    ``squash`` moves the mover's scale: its y axis stretches and shrinks by up to that share."""

    action: str
    frames: int
    seen: str
    expect: int | str
    heading: float = 0.0
    turn: float = 0.0
    speed: float = 1.0
    still: tuple[int, int] = (0, 0)
    parts: int = 1
    amount: float = 1.0
    leap: float = 0.0
    unskinned: float = 0.0
    reach: float = 0.0
    slack: int = 0
    squash: float = 0.0


@dataclass(frozen=True)
class Rig:
    """The rig with one set of variations. ``expect`` is ``kept``, or how the skip must be recorded;
    ``takes`` overrides a take's ``expect`` on this rig; ``rail`` names the joints only this rig has over or
    beside its control root, and how `prune_unskinned` must remove each."""

    name: str
    seen: str
    expect: str
    joints: tuple[Joint, ...]
    facing: dict | None
    armature: tuple[float, float, float] | None = None
    mover: str = "Pelvis"
    eye: str = "Head"
    takes: dict[str, int | str] | None = None
    rail: dict[str, str] | None = None

    @property
    def removed(self) -> dict[str, str]:
        return {**REMOVED, **(self.rail or {})}

    def outcome(self, take: Take) -> int | str:
        return (self.takes or {}).get(take.action, take.expect)


TAKES = (
    Take("Walk", 72, "a plain clip", 72),
    Take("Turn", 60, "one take split over two animations", 60, heading=40.0, turn=100.0, parts=2),
    Take("Long", 230, "a clip past the 200-frame limit", 200, heading=-70.0, speed=0.6),
    Take("Wait", 80, "a clip that holds still before and after it moves", 50, heading=15.0, still=(20, 10), slack=2),
    Take("Still", 40, "a clip in which nothing moves", "trim_static", amount=0.0),
    Take("Faint", 60, "a clip that barely moves", "low_activity", amount=0.004),
    Take("Leap", 60, "two actions joined: the root jumps between two frames", "jump", leap=40.0),
    Take("Carried", 60, "joints no vertex follows that move: a control root carries the trajectory, "
         "a pass-through holds a turn off its bind and slides along its bone, a leaf off its parent turns and slides", 60, heading=-20.0, unskinned=30.0),
    Take("Reach", 60, "leaves that translate: each hand and foot slides along its bone", 60, heading=-30.0, reach=0.5),
    Take("Squash", 60, "a joint whose uneven scale moves, above an unevenly scaled one: the pelvis stretches",
         60, heading=10.0, squash=0.5),
)
#: The joints of every rig that no vertex follows, and how `prune_unskinned` must remove each.
REMOVED = {"Nub": "leaf", "Ctrl": "root", "Neck": "passthrough", "Nape": "passthrough"}
#: What the reduction (Truebones' `reduce:` list) must remove from each kept rig, and how: nothing. Critter's
#: `HeadTwist` is a zero-length leaf, as an End Site is, but it turns its skin, so `drop_end_sites` keeps it.
REDUCED: dict[str, str] = {}


def _critter(name: str, seen: str, size: float, facing: dict | None, *, armature: tuple[float, float, float] | None = None,
             limbs: bool = True, expect: str = "kept", takes: dict[str, int | str] | None = None,
             twist: bool = False, rail: dict[str, str] | None = None) -> Rig:
    def limb(side: str, z: float) -> list[Joint]:
        return [
            Joint(f"{side}Thigh", "Pelvis", (0, -5 * size, 9 * z * size)),
            Joint(f"{side}Shin", f"{side}Thigh", (0, -28 * size, 0)),
            Joint(f"{side}Foot", f"{side}Shin", (0, -27 * size, 0)),
            Joint(f"{side}Arm", "Spine", (0, 15 * size, 18 * z * size)),
            Joint(f"{side}Hand", f"{side}Arm", (0, 0, 25 * z * size)),
        ]

    joints = [
        *([Joint("Rail", None, (0, 0, 0), bind=(0, 20, 0), skinned=False),
           Joint("Flag", "Rail", (12 * size, 30 * size, 0), bind=(0, 0, 40), skinned=False)] if rail else []),
        Joint("Ctrl", "Rail" if rail else None, (0, 6 * size, 0) if rail else (0, 0, 0), bind=(-90, 0, 0), skinned=False),
        Joint("Pelvis", "Ctrl", (0, 0, 60 * size), bind=(90, 0, 0)),
        Joint("Spine", "Pelvis", (0, 25 * size, 0), scale=(1.0, 1.4, 0.8) if armature else (1.0, 1.0, 1.0)),
        Joint("Neck", "Spine", (0, 20 * size, 0), bind=(0, 0, 25), skinned=False),
        Joint("Nape", "Neck", (0, 4 * size, 0), bind=(0, 15, 0), skinned=False),
        Joint("Head", "Nape", (0, 4 * size, 0)),
        Joint("Nub", "Head", (0, 0, 0), bind=(10, 20, 30), skinned=False),
        *(limb("L", -1.0) + limb("R", 1.0) if limbs else ()),
        *([Joint("HeadTwist", "Head", (0, 0, 0))] if twist else []),
    ]
    return Rig(name, seen, expect, tuple(joints), facing, armature, takes=takes, rail=rail)


PAIR = {"pair": {"right": "RThigh", "left": "LThigh"}}
RIGS = (
    _critter("Critter", "an armature in centimetres, nodes stored out of order, a skin on two meshes, "
             "a zero-length leaf under the head that turns its skin", 1.0, PAIR, twist=True),
    _critter("Stub", "a manifest with no facing pair", 0.4, None),
    _critter("Mirror", "an armature given as a matrix that mirrors and stretches, an unevenly scaled joint, "
             "a channel that drives no node, an extra yaw in the manifest", 0.7, {**PAIR, "extra_yaw_deg": 35.0},
             armature=(-UNIT, UNIT, 1.3 * UNIT)),
    _critter("Twig", "fewer joints than the recipe trains on", 1.0, None, limbs=False, expect="3 joints outside"),
    # The walk's distance does not shrink with the rig, so Faint still crosses a fifth of Mite's size: not faint.
    _critter("Mite", "a rig two centimetres tall that walks over a metre, far from the origin for its size", 0.02, PAIR,
             takes={"Faint": 60}),
    _critter("Puppet", "two roots no vertex follows, one under the other, and a leaf that hangs from them alone", 1.0, PAIR,
             rail={"Rail": "root", "Flag": "leaf"}),
)


def write_glb(path: Path, doc: dict, arrays: list[np.ndarray]) -> None:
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


def _quat(euler: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    return Rotation.from_euler("xyz", euler, degrees=True).as_quat().astype(np.float32)


def _bind(rig: Rig) -> dict[str, np.ndarray]:
    """Each joint's bind matrix in the armature's own centimetres."""
    world: dict[str, np.ndarray] = {}
    for joint in rig.joints:
        local = np.eye(4)
        local[:3, :3] = Rotation.from_euler("xyz", joint.bind, degrees=True).as_matrix() * joint.scale
        local[:3, 3] = joint.offset
        world[joint.name] = local if joint.parent is None else world[joint.parent] @ local
    return world


def _mesh(rig: Rig, world: dict[str, np.ndarray], only: str | None) -> list[np.ndarray]:
    """Positions, joints, weights and triangles: one octahedron about each skinned joint,
    two of its corners shared with the parent."""
    index = {joint.name: i for i, joint in enumerate(rig.joints)}
    positions, joints, weights, faces = [], [], [], []
    for joint in rig.joints:
        if not joint.skinned or (only and joint.name != only):
            continue
        parent = next((j for j in rig.joints if j.name == joint.parent), None)
        shared = parent is not None and parent.skinned and not only
        faces.append(FACES + len(positions) * 6)
        positions.append(world[joint.name][:3, 3] + (2.0 if only else 5.0) * OCTAHEDRON)
        joints.append([[index[joint.name], index[parent.name] if shared else 0, 0, 0]] * 6)
        weights.append([[1, 0, 0, 0]] * 4 + [[0.5, 0.5, 0, 0] if shared else [1, 0, 0, 0]] * 2)
    return [np.concatenate(positions).astype(np.float32), np.concatenate(joints).astype(np.uint16),
            np.concatenate(weights).astype(np.float32), np.concatenate(faces).reshape(-1)]


def _tracks(rig: Rig, take: Take, seed: int) -> dict[tuple[str, str], np.ndarray]:
    """``(joint, path)`` -> one value per frame; unskinned joints get none unless ``take.unskinned`` moves them."""
    above = Rotation.from_matrix(_bind(rig)[next(j.parent for j in rig.joints if j.name == rig.mover)][:3, :3]).inv()
    rng = np.random.default_rng(seed)
    moving = np.zeros(take.frames)
    moving[take.still[0]: take.frames - take.still[1]] = 1.0
    phase = np.cumsum(moving) * 2 * np.pi / 24
    travelled = np.cumsum(moving) / FPS
    progress = np.cumsum(moving) / max(moving.sum(), 1.0)
    yaw = take.heading + take.turn * progress
    tracks: dict[tuple[str, str], np.ndarray] = {}

    def slide(joint: Joint, share: float) -> np.ndarray:
        return (np.asarray(joint.offset) * (1.0 + share * np.sin(phase)[:, None])).astype(np.float32)

    for joint in rig.joints:
        if not joint.skinned:
            if not take.unskinned:
                continue
            bind = Rotation.from_euler("xyz", joint.bind, degrees=True)
            if joint.parent is None:
                reach = float(np.linalg.norm(next(j.offset for j in rig.joints if j.name == rig.mover)))
                carry = np.asarray(joint.offset) + reach * progress[:, None] * np.array([0.6, 0.0, -0.4])
                tracks[joint.name, "translation"] = carry.astype(np.float32)
                turn = Rotation.from_euler("y", take.unskinned * progress[:, None], degrees=True)
                tracks[joint.name, "rotation"] = (turn * bind).as_quat().astype(np.float32)
            elif any(j.parent == joint.name for j in rig.joints):
                held = bind * Rotation.from_euler("z", take.unskinned, degrees=True)
                tracks[joint.name, "rotation"] = np.tile(held.as_quat(), (take.frames, 1)).astype(np.float32)
                tracks[joint.name, "translation"] = slide(joint, 0.5)
            elif np.any(joint.offset):
                # `prune_unskinned` keeps a still leaf under a joint that turns: the slide is what removes this one
                turn = Rotation.from_euler("z", take.unskinned * np.sin(phase)[:, None], degrees=True)
                tracks[joint.name, "rotation"] = (bind * turn).as_quat().astype(np.float32)
                tracks[joint.name, "translation"] = slide(joint, 0.5)
            continue
        swing = take.amount * rng.uniform(8, 30, size=3) * np.sin(phase[:, None] * rng.integers(1, 3, size=3) + rng.uniform(0, 6, size=3))
        if joint.name == rig.mover:
            height = float(np.linalg.norm(joint.offset))
            heading = np.radians(yaw)
            step = take.amount * take.speed * 60.0 * np.gradient(travelled, axis=0)
            place = np.cumsum(np.stack([np.cos(heading) * step, np.zeros_like(step), -np.sin(heading) * step], axis=1), axis=0)
            place[:, 1] = height + take.amount * 0.04 * height * np.sin(2 * phase)
            place[take.frames // 2:, 0] += take.leap * height
            tracks[joint.name, "translation"] = above.apply(place).astype(np.float32)
            swing = np.stack([0.2 * swing[:, 0], yaw, 0.2 * swing[:, 2]], axis=1)
            tracks[joint.name, "rotation"] = (above * Rotation.from_euler("xyz", swing, degrees=True)).as_quat().astype(np.float32)
            if take.squash:
                stretch = 1.0 + take.squash * np.sin(phase)[:, None] * np.array([0.0, 1.0, 0.0])
                tracks[joint.name, "scale"] = (np.asarray(joint.scale) * stretch).astype(np.float32)
            continue
        tracks[joint.name, "rotation"] = _quat(swing)
        if take.reach and not any(j.parent == joint.name for j in rig.joints):
            tracks[joint.name, "translation"] = slide(joint, take.reach)
    return tracks


def _document(rig: Rig) -> tuple[dict, list[np.ndarray], dict[str, str]]:
    """The glTF document, its accessors, and each take's animation indices as the clip index writes them."""
    order = [joint.name for joint in reversed(rig.joints)]
    node = {name: i + 1 for i, name in enumerate(order)}
    world = _bind(rig)
    nodes = [{"name": "Armature", "scale": [UNIT] * 3, "children": [node[rig.joints[0].name]]}]
    if rig.armature:
        nodes[0]["matrix"] = np.diag([*rig.armature, 1.0]).T.reshape(-1).tolist()
        del nodes[0]["scale"]
    for name in order:
        joint = next(j for j in rig.joints if j.name == name)
        entry = {"name": name, "translation": list(map(float, joint.offset)), "rotation": _quat(joint.bind).tolist(),
                 "scale": list(joint.scale)}
        children = [node[j.name] for j in rig.joints if j.parent == name]
        nodes.append({**entry, "children": children} if children else entry)
    body, eye = len(nodes), len(nodes) + 1
    nodes += [{"name": "body", "mesh": 0, "skin": 0}, {"name": "eye", "mesh": 1, "skin": 0}]
    # a node of no skin under a joint, as a prop is: nothing drives it
    nodes.append({"name": "Prop", "translation": [5, 0, 0], "rotation": _quat((40, 0, 20)).tolist()})
    nodes[node["Spine"]]["children"] = [*nodes[node["Spine"]]["children"], len(nodes) - 1]
    inverse = np.stack([np.linalg.inv(world[joint.name]) for joint in rig.joints])
    arrays = [inverse.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), *_mesh(rig, world, None), *_mesh(rig, world, rig.eye)]
    meshes = [{"primitives": [{"attributes": {"POSITION": first, "JOINTS_0": first + 1, "WEIGHTS_0": first + 2}, "indices": first + 3}]}
              for first in (1, 5)]
    animations, indices = [], {}
    for seed, take in enumerate(TAKES):
        tracks = _tracks(rig, take, seed + 100 * RIGS.index(rig))
        times = len(arrays)
        arrays.append((np.arange(take.frames) / FPS).astype(np.float32))
        groups = [list(tracks)] if take.parts == 1 else [[k for k in tracks if k[0] == rig.mover], [k for k in tracks if k[0] != rig.mover]]
        indices[take.action] = " ".join(str(len(animations) + i) for i in range(len(groups)))
        for part, keys in enumerate(groups):
            channels, samplers = [], []
            for joint, path in keys:
                channels.append({"sampler": len(samplers), "target": {"node": node[joint], "path": path}})
                samplers.append({"input": times, "output": len(arrays)})
                arrays.append(tracks[joint, path])
            if rig.armature:
                channels.append({"sampler": 0, "target": {"path": "weights"}})
            label = take.action if len(groups) == 1 else f"part{part}|{take.action}"
            animations.append({"name": label, "channels": channels, "samplers": samplers})
    doc = {"scenes": [{"nodes": [0, body, eye]}], "nodes": nodes, "meshes": meshes, "animations": animations,
           "skins": [{"joints": [node[joint.name] for joint in rig.joints], "inverseBindMatrices": 0}]}
    return doc, arrays, indices


def write_raw() -> None:
    """Each rig's GLB under `RAW`, its manifest under `ROOT`, and the clip index."""
    rows = ["rig,action,file,animation"]
    (RAW / "source" / "glb").mkdir(parents=True, exist_ok=True)
    for rig in RIGS:
        doc, arrays, indices = _document(rig)
        write_glb(RAW / "source" / "glb" / f"{rig.name}.glb", doc, arrays)
        rows += [f"{rig.name},{action},glb/{rig.name}.glb,{animation}" for action, animation in indices.items()]
        manifest = ROOT / "rigs" / rig.name / "manifest.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(yaml.safe_dump({"skeleton": rig.name, "rest_pose": None, "up_axis": "+Y", "facing": rig.facing}, sort_keys=False))
    (ROOT / "clips.csv").write_text("\n".join(rows) + "\n")


def build() -> None:
    """Write the corpus afresh and run every stage on it, as a user would."""
    shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(ROOT, ignore_errors=True)
    write_raw()
    for script in STAGES:
        run = subprocess.run([sys.executable, script, "--data", NAME], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise RuntimeError(f"{script} --data {NAME} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")


if __name__ == "__main__":
    build()
