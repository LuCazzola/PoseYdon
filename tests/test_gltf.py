"""The GLB reader and writer against a file built here from known numbers, and the motion verifier
(`scripts/verify_motion.py`) on the GLB rigs of `synthetic_glb`: green on a good clip, red on a broken one."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import synthetic_glb
from scipy.spatial.transform import Rotation
from synthetic_glb import write_glb

from poseydon.core.animation import Animation, RigidBodyAnimation
from poseydon.export import RigRecord
from poseydon.features.reduce import apply_reduction
from poseydon.io.gltf import GLB
from scripts import verify_motion
from scripts.verify_motion import build, file_case, judge, load_config
from tools.verify.bvh import bvh_checks
from tools.verify.case import load_case
from tools.verify.report import Report, Status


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
    write_glb(path, doc, arrays)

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

    # the skin whole, in the file's own skin space: no animation, no scene placement
    skin, other = glb.skin_data()
    assert (skin.mesh, other.mesh) == ("body", "eye") and skin.links == ("hip", "nub", "nub.001")
    assert skin.points.shape == (3, 3) and skin.faces.tolist() == [[0, 1, 2]] and other.faces.shape == (0, 3)
    assert np.allclose(skin.link_bind[:, :3, 3], [[0, 0, 0], [0, 50, 0], [0, 75, 0]])
    assert np.allclose(skin.link_bind[:, :3, :3], np.eye(3)) and np.allclose(skin.mesh_bind, np.eye(4))
    assert [i.tolist() for i in skin.indices] == [[0, 1, 2], [0, 1, 2], []]
    assert [w.tolist() for w in skin.weights] == [[0.75] * 3, [0.25] * 3, []]
    held = glb.inventory()
    assert held.meshes == {"body": (3, 1, True), "eye": (2, 0, True)} and held.unweighted == {"body": 0, "eye": 0}
    assert held.clusters["eye"] == ("hip", "nub", "nub.001") and held.frames == (0, 30)
    assert (held.unit_cm, held.up_axis, held.fps, held.unsupported) == (100.0, "+Y", 30.0, ())

    # The writer: a clip on this file by node name reads back where it was put, at the nodes' own scale; the
    # undriven `nub.001` rides on `nub`; mesh, skin and node tree are the file's; the old takes' bytes are gone.
    swing = Rotation.from_euler("x", [[0], [30], [60]], degrees=True).as_quat()
    anim = Animation(np.stack([np.tile(ident, (3, 1)), swing], axis=1), np.array([[[0, 1, i], [0, 1, 0]] for i in range(3)], float),
                     np.array([[0, 1, 0], [0, 1, 0]], float), np.array([-1, 0]), ("hip", "nub"), 10.0)
    GLB.from_animation(anim, path).write(tmp_path / "out.glb")
    back = GLB.read(tmp_path / "out.glb", animation=0, fps=10.0)
    assert back.names == glb.names and np.array_equal(back.parents, glb.parents) and len(back.animations) == 1
    world, (pos, rot) = back.world(), anim.global_transforms()
    assert len(world) == 3 and np.allclose(world[:, 1:3, :3, 3], pos, atol=1e-6)
    assert np.allclose(world[:, 1:3, :3, :3], Rotation.from_quat(rot.reshape(-1, 4)).as_matrix().reshape(3, 2, 3, 3) * 0.02, atol=1e-6)
    assert np.allclose(world[:, 3, :3, 3], pos[:, 1] + Rotation.from_quat(rot[:, 1]).apply([0, 0.5, 0]), atol=1e-6)
    assert back.doc["meshes"] == glb.doc["meshes"] and all(np.array_equal(back.accessor(i), glb.accessor(i)) for i in (0, *range(5, 11)))
    assert "bufferView" not in back.doc["accessors"][2]


def _status(report: Report, check: str, file: str | None = None) -> set[Status]:
    return {c.status for c in report.checks if c.id == check and file in (None, c.where.get("file"))}


def _edit(path: Path, index: int, change) -> None:
    """Rewrite accessor ``index`` (float32) of ``path`` as ``change`` of its values."""
    glb = GLB.read(path, animation=None)
    accessor = glb.doc["accessors"][index]
    at = glb.doc["bufferViews"][accessor["bufferView"]].get("byteOffset", 0) + accessor.get("byteOffset", 0)
    data = change(glb.accessor(index).copy()).astype(np.float32).tobytes()
    glb.blob = glb.blob[:at] + data + glb.blob[at + len(data):]
    glb.write(path)


def test_verifier_judges_a_glb_rig(tmp_path, request):
    """A built round trip of a GLB rig is PASS, and each fault put in its files turns the check that owns it red.
    No Blender here: C6 is NOT RUN, a side check that never enters the verdict.
    Puppet, restored with no clip record, keeps its removed joints at their place."""
    if request.config.getoption("--dataset") != synthetic_glb.NAME:
        synthetic_glb.build()
    name, root, raw = synthetic_glb.NAME, synthetic_glb.ROOT, synthetic_glb.RAW / "source" / "glb" / "Critter.glb"
    run = build(name, "Critter", "Carried", tmp_path)
    good = judge(run)
    assert good.verdict is Status.PASS, good.summary()
    assert {"C1", "C2a", "C2b-untraced", "C2b-rest", "C3-shape", "C3-placement", "C5-range", "C5-stretch", "C5-stability"} \
        <= {c.id for c in good.checks if c.status is Status.PASS}
    # a mirrored, unevenly scaled armature; one take in two animations
    mirror = judge(build(name, "Mirror", "Turn", tmp_path))
    assert mirror.verdict is Status.PASS, mirror.summary()

    back, prepared = run / "4_roundtrip.glb", root / "clips" / "Critter" / "Carried.npz"
    alone = judge(file_case(back, None, tmp_path / "file", name, "Critter", prepared))
    assert alone.verdict is Status.PASS, alone.summary()
    several = judge(file_case(back, raw, tmp_path / "several"))   # the vendor file holds every take of the rig
    assert _status(several, "C1") == _status(several, "C2a") == {Status.PASS}, several.summary()
    clip = load_case(run)
    lines = bvh_checks(run / "1_source.bvh", clip.clip_fbx, "glb", None, load_config(), animation=clip.clip_animation)
    assert {c.id: c.status for c in lines}["B2-joints"] is Status.PASS, lines

    whole = back.read_bytes()
    glb = GLB.read(back)
    animation, skin = glb.doc["animations"][0], glb.doc["skins"][0]

    def turn_a_joint(path: Path) -> None:
        thigh = glb.names.index("LThigh")
        channel = next(c for c in animation["channels"] if c["target"] == {"node": thigh, "path": "rotation"})
        turn = Rotation.from_euler("x", 25, degrees=True)
        _edit(path, animation["samplers"][channel["sampler"]]["output"], lambda q: (Rotation.from_quat(q) * turn).as_quat())

    def move_a_bind(path: Path) -> None:
        body = glb.skin_data()[0]
        thigh = [glb.names[j] for j in skin["joints"]].index("LThigh")
        assert len(body.indices[thigh])

        def move(m):
            m[thigh, 12:15] += [0.05 * np.ptp(body.points, axis=0).max(), 0, 0]
            return m

        _edit(path, skin["inverseBindMatrices"], move)

    def remove_the_skin(path: Path) -> None:
        scene = GLB.read(path)
        del scene.nodes[scene.names.index("body")]["skin"]
        scene.write(path)

    def slow_the_keys(path: Path) -> None:
        _edit(path, animation["samplers"][0]["input"], lambda t: t * 1.5)

    def cut_in_half(path: Path) -> None:
        path.write_bytes(whole[: len(whole) // 2])

    PASS, FAIL, NOT_RUN = {Status.PASS}, {Status.FAIL}, Status.NOT_RUN
    for fault, want in (
        (turn_a_joint, {"C2b-untraced": FAIL, "C5-stability": FAIL, "C2a": PASS}),
        (move_a_bind, {"C1": FAIL, "C2a": FAIL, "C2b-untraced": PASS}),
        (remove_the_skin, {"C1": FAIL}),
        (slow_the_keys, {"C1": FAIL}),
        (cut_in_half, {"C1": FAIL}),
    ):
        fault(back)
        report = judge(run, accept_changed=True, sheets=False)
        found = {check: _status(report, check, "4_roundtrip" if check == "C2a" else None) for check in want}
        assert found == want and report.verdict is Status.FAIL, f"{fault.__name__}: {report.summary()}"
        if fault is remove_the_skin:   # the other mesh is still judged
            assert NOT_RUN in _status(report, "C2a", "4_roundtrip")
        if fault is turn_a_joint:   # the same file with no source clip
            alone = judge(file_case(back, None, tmp_path / "turned", name, "Critter", prepared), sheets=False)
            assert alone.verdict is Status.FAIL, alone.summary()
        back.write_bytes(whole)

    # the model view written 20 degrees off about +Y: the shape is right, the place is not
    record = RigRecord.load(root, "Critter", rigs_dir=root / "rigs")
    model = apply_reduction(RigidBodyAnimation.load(prepared).as_rigid_body(joint_translation="drop"), record.reduction)
    placed, space = record.placement(model, facing_from="Carried")
    off = np.eye(4)
    off[:3, :3] = Rotation.from_euler("y", 20, degrees=True).as_matrix()
    GLB.from_animation(placed, record.asset, off @ space, record.fixed).write(run / "3_model.glb")
    report = judge(run, accept_changed=True, sheets=False)
    assert _status(report, "C3-placement", "3_model") == FAIL and _status(report, "C3-shape", "3_model") == PASS, report.summary()

    # Puppet restored with no clip record, as a generated clip is. Its two removed roots and the leaf under them ride the
    # pelvis at their bind offsets. The verifier cannot judge the roots: a GLB with no record holds them at the asset's place.
    puppet = RigRecord.load(root, "Puppet", rigs_dir=root / "rigs")
    vendor = GLB.read(synthetic_glb.RAW / "source" / "glb" / "Puppet.glb", None)
    bind = dict(zip(vendor.names, vendor.bind_matrices()[:, :3, 3]))
    for action in ("Walk", "Carried"):
        walk = RigidBodyAnimation.load(root / "clips" / "Puppet" / f"{action}.npz").as_rigid_body(joint_translation="drop")
        restored = puppet.restore(walk)
        canonical, placed_at = (dict(zip(a.names, a.global_positions().transpose(1, 0, 2))) for a in (walk, restored))
        # a prepared clip faces +Z, its left on +X, on the ground: here it takes the rest pose's facing, size and height
        left = bind["LThigh"] - bind["RThigh"]
        size = np.linalg.norm(left) / np.linalg.norm(canonical["LThigh"][0] - canonical["RThigh"][0])
        x, up = left / np.linalg.norm(left), np.array([0.0, 1.0, 0.0])
        kept = np.array([bind[n] for n in walk.names])
        pelvis = size * canonical["Pelvis"] @ np.stack([x, up, np.cross(x, up)]) + kept[:, 1].min() * up
        far = {n: np.linalg.norm(placed_at[n] - (pelvis + bind[n] - bind["Pelvis"]), axis=-1).max()
               for n in ("Rail", "Ctrl", "Flag", "Pelvis")}
        off_place = {n: float(d) for n, d in far.items() if not d <= 1e-5 * np.ptp(kept, axis=0).max()}
        assert not off_place, f"Puppet {action}, restored with no record: joints off their place, by {off_place}"


def test_smoke_runs_what_the_config_names(tmp_path, monkeypatch, capsys):
    """`--smoke` takes every dataset under `smoke:`, `--data` one of them, and a corpus that is not here is skipped by name."""
    real = verify_motion.load_data

    def load_data(name):
        data = real("synthetic_glb")
        paths = dataclasses.replace(data.paths, raw=str(tmp_path / name / "raw"), root=str(tmp_path / name))
        return dataclasses.replace(data, paths=paths)

    built = []

    def build(data, rig, clip, *args):
        built.append((data, rig, clip))
        return tmp_path

    monkeypatch.setattr(verify_motion, "load_data", load_data)
    monkeypatch.setattr(verify_motion, "load_config",
                        lambda: {"smoke": {"one": ["A", "B"], "gone": ["C"], "extra": {"B": ["walk"]}}})
    monkeypatch.setattr(verify_motion, "build", build)
    (tmp_path / "one" / "raw").mkdir(parents=True)
    (tmp_path / "one" / "cache").mkdir()

    def run(*argv):
        built.clear()
        monkeypatch.setattr("sys.argv", ["verify_motion", "build", "--smoke", *argv])
        with pytest.raises(SystemExit) as stop:
            verify_motion.main()
        return stop.value.code, capsys.readouterr().out

    one = [("one", "A", None), ("one", "B", None), ("one", "B", "walk")]
    code, out = run()
    assert built == one and code == 0 and "FAILED" not in out, out
    assert out.splitlines()[-2:] == ["smoke: one, 3 of 3 runs built", f"smoke: gone skipped, no folder {tmp_path}/gone/raw"]
    code, out = run("--data", "one")
    assert built == one and code == 0 and "gone" not in out, out
    code, out = run("--data", "gone")
    assert not built and code not in (0, None) and f"smoke: gone skipped, no folder {tmp_path}/gone/raw" in out, out
    assert run("--data", "other")[0] == 2

    def fail_on_a(data, rig, clip, *args):
        if rig == "A":
            raise ValueError("broken rig")
        return build(data, rig, clip)

    monkeypatch.setattr(verify_motion, "build", fail_on_a)
    code, out = run("--data", "one")
    assert code not in (0, None) and "A: FAILED" in out and "smoke: one, 2 of 3 runs built" in out, out

    (tmp_path / "one" / "cache").rmdir()
    _, out = run("--data", "one")
    assert not built and f"{tmp_path}/one/cache" in out, out
