"""The synthetic corpus: two small rigs and their clips, made in code so the suite
runs with no licensed file. The raw BVH text is written by hand here, not by
`poseydon.io.bvh`, so the round trip has a source the library did not produce.
Between them the rigs carry a locator root, a Z-up source, a posed rest, a joint
whose position channels stretch it along its bone, a still joint, End Sites and a
zero-length child of the root.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

NAME = "synthetic"
RAW = Path("data/_raw") / NAME
ROOT = Path("data") / NAME
FPS = 30
ROTATION = ("Zrotation", "Xrotation", "Yrotation")
POSITION = ("Xposition", "Yposition", "Zposition")
STAGES = ("scripts/process_dataset_truebones.py", "scripts/build_features.py")

Vec = tuple[float, float, float]


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str | None
    offset: Vec
    end: Vec | None = None
    position: bool = False
    stretch: float = 0.0


@dataclass(frozen=True)
class Clip:
    action: str
    frames: int
    heading: float = 0.0
    speed: float = 0.0
    swing: float = 0.0


@dataclass(frozen=True)
class Rig:
    name: str
    joints: tuple[Joint, ...]
    mover: str
    stand: Vec
    up: int
    manifest: dict
    rest: dict[str, Vec] = field(default_factory=dict)
    still: dict[str, Vec] = field(default_factory=dict)


CLIPS = (
    Clip("rest", 1),
    Clip("walk", 64, heading=0.0, speed=60.0, swing=20.0),
    Clip("turn", 64, heading=75.0, speed=30.0, swing=15.0),
    Clip("hop", 48, heading=-130.0, speed=10.0, swing=25.0),
    Clip("idle", 40, heading=20.0, speed=0.0, swing=4.0),
)


def _limb(side: str, names: tuple[str, ...], parent: str, offsets: tuple[Vec, ...], end: Vec) -> list[Joint]:
    chain = []
    for i, (name, offset) in enumerate(zip(names, offsets)):
        last = i == len(names) - 1
        chain.append(Joint(side + name, parent, offset, end=end if last else None))
        parent = side + name
    return chain


def _biped() -> Rig:
    """Y-up and facing +X, rooted at a ground locator above which `Hips` carries the motion."""
    joints = [
        Joint("Ground", None, (0, 0, 0), position=True),
        Joint("Hips", "Ground", (0, 95, 0), position=True),
        Joint("Spine", "Hips", (0, 12, 0)),
        Joint("Chest", "Spine", (0, 14, 0)),
        Joint("Neck", "Chest", (0, 16, 0)),
        Joint("Head", "Neck", (0, 8, 0), end=(0, 12, 0), position=True, stretch=0.5),
        Joint("Prop", "Chest", (-10, 5, 0), end=(-8, 0, 0)),
    ]
    for side, z in (("L", -1.0), ("R", 1.0)):
        joints += _limb(side, ("Arm", "ForeArm", "Hand"), "Chest", ((0, 12, 16 * z), (0, 0, 26 * z), (0, 0, 24 * z)), (0, 0, 8 * z))
        joints += _limb(side, ("Thigh", "Shin", "Foot", "Toe"), "Hips", ((0, -5, 9 * z), (0, -42, 0), (0, -40, 0), (12, -6, 0)), (0, 0, 0))
    manifest = {
        "skeleton": "Biped", "rest_pose": "rest.bvh", "promote_root": "Hips", "ground": "joints",
        "facing": {"hips": {"right": "RThigh", "left": "LThigh"}, "shoulders": {"right": "RArm", "left": "LArm"}},
        "foot_joints": ["LFoot", "LToe", "RFoot", "RToe"], "tags": ["biped"],
    }
    return Rig("Biped", tuple(joints), "Hips", (0, 95, 0), up=1, manifest=manifest,
               rest={"LArm": (0, -35, 0), "RArm": (0, 35, 0), "Spine": (4, 0, 0)}, still={"Prop": (0, 0, 20)})


def _quad() -> Rig:
    """Z-up and facing -Y, with a zero-length `Pelvis` as the root's only child."""
    joints = [
        Joint("Root", None, (0, 0, 0), position=True),
        Joint("Pelvis", "Root", (0, 0, 0)),
        Joint("Spine1", "Pelvis", (0, -25, 0)),
        Joint("Spine2", "Spine1", (0, -25, 0)),
        Joint("Neck", "Spine2", (0, -12, 10)),
        Joint("Head", "Neck", (0, -10, 8), end=(0, -12, 0)),
        Joint("Tail1", "Pelvis", (0, 12, 4)),
        Joint("Tail2", "Tail1", (0, 14, 0)),
        Joint("Tail3", "Tail2", (0, 14, 0), end=(0, 10, 0)),
    ]
    for side, x in (("L", 1.0), ("R", -1.0)):
        for part, parent in (("Front", "Spine2"), ("Hind", "Pelvis")):
            joints += _limb(side + part, ("Leg", "Shin", "Foot"), parent, ((10 * x, 0, -5), (0, 0, -28), (0, 0, -25)), (0, -6, 0))
    manifest = {
        "skeleton": "Quad", "rest_pose": "rest.bvh", "up_axis": "+Z", "ground": "joints",
        "facing": {"hips": {"right": "RHindLeg", "left": "LHindLeg"}, "shoulders": {"right": "RFrontLeg", "left": "LFrontLeg"}},
        "foot_joints": ["LFrontFoot", "RFrontFoot", "LHindFoot", "RHindFoot"], "tags": ["quadruped"],
    }
    return Rig("Quad", tuple(joints), "Root", (0, 0, 58), up=2, manifest=manifest, rest={"Tail1": (0, -20, 0)})


RIGS = (_biped(), _quad())


def _hierarchy(rig: Rig) -> tuple[str, list[Joint]]:
    """The HIERARCHY block and the joints in the order their channels are written."""
    children: dict[str | None, list[Joint]] = {}
    for joint in rig.joints:
        children.setdefault(joint.parent, []).append(joint)
    lines, order = ["HIERARCHY"], []

    def emit(joint: Joint, depth: int) -> None:
        pad = "  " * depth
        channels = (POSITION + ROTATION) if joint.position else ROTATION
        order.append(joint)
        lines.extend([
            f"{pad}{'ROOT' if joint.parent is None else 'JOINT'} {joint.name}", pad + "{",
            f"{pad}  OFFSET {joint.offset[0]:.6f} {joint.offset[1]:.6f} {joint.offset[2]:.6f}",
            f"{pad}  CHANNELS {len(channels)} {' '.join(channels)}",
        ])
        for child in children.get(joint.name, []):
            emit(child, depth + 1)
        if joint.end is not None:
            lines.extend([f"{pad}  End Site", pad + "  {",
                          f"{pad}    OFFSET {joint.end[0]:.6f} {joint.end[1]:.6f} {joint.end[2]:.6f}", pad + "  }"])
        lines.append(pad + "}")

    emit(children[None][0], 0)
    return "\n".join(lines), order


def _motion(rig: Rig, clip: Clip, order: list[Joint], seed: int) -> np.ndarray:
    """``(frames, channels)``: smooth swings about the rest pose, the mover travelling along the clip's heading."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, clip.frames)[:, None]
    yaw = ROTATION.index("XYZ"[rig.up] + "rotation")
    ground = [axis for axis in range(3) if axis != rig.up]
    columns = []
    for joint in order:
        cycles, phase, gain = rng.integers(1, 3, 3), rng.uniform(0.0, 1.0, 3), rng.uniform(0.3, 1.0, 3)
        euler = gain * clip.swing * np.sin(2 * np.pi * (cycles * t + phase)) + np.asarray(rig.rest.get(joint.name, (0, 0, 0)))
        place = np.asarray(joint.offset, dtype=float) * (1.0 + joint.stretch * np.sin(2 * np.pi * cycles[0] * t))
        if joint.name in rig.still:
            euler = np.tile(np.asarray(rig.still[joint.name], dtype=float), (clip.frames, 1))
        elif joint.name == rig.mover:
            euler = 0.3 * euler
            euler[:, yaw] += clip.heading
            place = np.tile(np.asarray(rig.stand, dtype=float), (clip.frames, 1))
            angle = np.radians(clip.heading)
            place[:, ground[0]] += clip.speed * t[:, 0] * np.cos(angle)
            place[:, ground[1]] += clip.speed * t[:, 0] * np.sin(angle)
            place[:, rig.up] += 0.1 * clip.swing * np.sin(4 * np.pi * t[:, 0])
        elif joint.parent is None:
            euler = np.zeros((clip.frames, 3))
        columns.extend([place, euler] if joint.position else [euler])
    return np.concatenate(columns, axis=1)


def write_raw() -> None:
    """The raw BVH files under `RAW` and each rig's manifest under `ROOT`."""
    for rig in RIGS:
        source = RAW / "source" / rig.name
        source.mkdir(parents=True, exist_ok=True)
        hierarchy, order = _hierarchy(rig)
        for seed, clip in enumerate(CLIPS):
            values = _motion(rig, clip, order, seed + 100 * RIGS.index(rig))
            rows = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in values)
            (source / f"{clip.action}.bvh").write_text(
                f"{hierarchy}\nMOTION\nFrames: {clip.frames}\nFrame Time: {1.0 / FPS:.10f}\n{rows}\n")
        manifest = ROOT / "rigs" / rig.name / "manifest.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(yaml.safe_dump(rig.manifest, sort_keys=False))


def build() -> None:
    """Write the corpus afresh and run stage 1 and stage 2 on it, as a user would."""
    shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(ROOT, ignore_errors=True)
    write_raw()
    for script in STAGES:
        run = subprocess.run([sys.executable, script, "--data", NAME], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise RuntimeError(f"{script} --data {NAME} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")


if __name__ == "__main__":
    build()
