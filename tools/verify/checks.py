"""The verifier's checks. Each takes a `Case` and returns `Check` lines, on FBX and on GLB files alike.

A GLB is read by PoseYdon's own reader (`poseydon.io.gltf`), which also serves the writer: an error common to
both is seen by C6 (Blender) alone."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from poseydon.build.prepare import similarity
from poseydon.io.bvh import BVH
from poseydon.io.scene import Inventory, SkinData
from tools.verify import laws
from tools.verify.case import NO_REST, Case, LossRecord, index_takes, rig_take, sample_frames, ZeroRecord, loss_record, recorded_space, zero_record
from tools.verify.report import Check, Evidence, Status, not_applicable
from tools.verify.scene import Take, asset_take, frame_numbers, is_glb, open_scene, parents_first, take_animations
from tools.verify.sheet import sheet
from tools.verify.skin import deform, extent

ZERO = "5_zero"


@dataclass
class _Read:
    inventory: Inventory
    bind: np.ndarray
    mesh_bind: dict[str, np.ndarray]


def _path(file: Path | Take) -> Path:
    return file.path if isinstance(file, Take) else file


def _read(file: Path | Take) -> _Read:
    """The inventory and bind matrices of ``file``. A GLB's are its skins' own: its world bind (`GLB.bind_matrices`)
    moves with the clip and the placement, so it cannot be compared across files."""
    scene = open_scene(file)
    try:
        if is_glb(_path(file)):
            return _Read(scene.inventory(), np.zeros((0, 4, 4)), {s.mesh: s.link_bind for s in scene.skin_data()})
        return _Read(scene.inventory(), scene.bind_matrices(),
                     {s.mesh: s.mesh_bind for s in scene.skin_data()})
    finally:
        scene.close()


def _evidence(case: Case) -> Evidence:
    """KingCobra's reference skin is a repaired copy of the vendor file."""
    return Evidence.DERIVED if "cache/repaired/" in case.skin_fbx.as_posix() else Evidence.INDEPENDENT


def _close(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def _diff(a, b) -> str:
    """A short sentence on how two inventory fields differ."""
    if isinstance(a, (str, float)):
        return f"{a} -> {b}"
    a, b = (list(x.items() if isinstance(x, dict) else x) for x in (a, b))
    return f"{len(a)} -> {len(b)} entries, missing {[x for x in a if x not in b][:3]}, new {[x for x in b if x not in a][:3]}"


def _differences(want: _Read, got: _Read, want_clip: Inventory, tol: float,
                 window: tuple[int, int, int] | None = None, timed: bool = True) -> list[str]:
    """What ``got`` lacks or changes against the reference ``want`` (clip timing against ``want_clip``;
    with a recorded ``window`` over the vendor keys, the file's frame count against the window's length)."""
    w, g = want.inventory, got.inventory
    out = []
    for field in ("nodes", "parents", "meshes", "unweighted", "materials", "textures", "unit_cm", "up_axis"):
        if getattr(w, field) != getattr(g, field):
            out.append(f"{field}: {_diff(getattr(w, field), getattr(g, field))}")
    for mesh in w.clusters.keys() & g.clusters.keys():
        if sorted(w.clusters[mesh]) != sorted(g.clusters[mesh]):
            out.append(f"clusters of {mesh}: {len(w.clusters[mesh])} -> {len(g.clusters[mesh])}")
    if w.clusters.keys() != g.clusters.keys():
        out.append(f"skinned meshes: {sorted(w.clusters)} -> {sorted(g.clusters)}")
    if not _close(want.bind, got.bind, tol):
        out.append("bind matrices differ")
    if want.mesh_bind.keys() == got.mesh_bind.keys() and not all(
        _close(want.mesh_bind[k], got.mesh_bind[k], tol) for k in want.mesh_bind
    ):
        out.append("mesh bind matrices differ")
    # the zero file is one pose, not a clip
    if not timed:
        return out
    if window is not None:
        vendor, count = want_clip.frames, g.frames[1] - g.frames[0] + 1
        expected = len(range(vendor[1] - vendor[0] + 1)[slice(*window)])
        if count != expected:
            out.append(f"frame count: {expected} (vendor keys {vendor[0]}-{vendor[1]}, window {window}) -> {count}")
    elif want_clip.frames != g.frames:
        out.append(f"frame range: {want_clip.frames} -> {g.frames}")
    if want_clip.fps != g.fps and not (np.isnan(g.fps) and np.isnan(want_clip.fps)):
        out.append(f"fps: {want_clip.fps} -> {g.fps}")
    return out


def c1_inventory(case: Case, tol: float, run: dict | None = None) -> list[Check]:
    """Nodes, hierarchy, meshes, skin clusters, binds, materials, textures, units, up axis,
    fps and frame count (against the clip's recorded window) of each file against the rig's reference; the clip's own vendor
    file is held to the same, and a disagreement with the reference is noted in ``run["vendor_disagreement"]`` (information, not a check)."""
    evidence = _evidence(case)
    try:
        reference, clip = _read(case.skin_take), _read(case.clip_take)
    except Exception as error:  # noqa: BLE001 - an unreadable reference is a finding, not a crash
        return [Check("C1", Status.FAIL, evidence, note=f"unreadable reference: {error}")]
    problems, unsupported = [], list(reference.inventory.unsupported)
    for name, path in case.files.items():
        try:
            got = _read(path)
            # a `file` run has no clip to count against
            timing = replace(clip.inventory, frames=got.inventory.frames) if name == "file" else clip.inventory
            found = _differences(reference, got, timing, tol, case.window, name != ZERO)
            unsupported += got.inventory.unsupported
        except Exception as error:  # noqa: BLE001 - an unreadable file is a problem line, not a crash
            found = [f"unreadable: {error}"]
        problems += [f"{name} ({path.name}): {line}" for line in found]
    checks = [Check("C1", Status.FAIL if problems else Status.PASS, evidence,
                    value=float(len(problems)), limit=0.0, where={"files": list(case.files)},
                    note="; ".join(problems))]
    if unsupported:
        checks.append(Check("C1:unsupported", Status.NOT_RUN, evidence, note="; ".join(dict.fromkeys(unsupported))))
    if case.clip_take != case.skin_take:
        split = _differences(reference, clip, clip.inventory, tol)
        if split and run is not None:
            run["vendor_disagreement"] = f"{case.clip_fbx.name}: " + "; ".join(split)
    return checks


def reference_skin(case: Case) -> list[SkinData]:
    """The rig's reference skin: mesh, clusters and bind of ``case.skin_fbx``."""
    scene = open_scene(case.skin_take)
    try:
        return scene.skin_data()
    finally:
        scene.close()


def _worst(ref: np.ndarray, got: np.ndarray) -> tuple[float, int, int]:
    """Largest distance of ``(F, V, 3)`` arrays, with its frame and vertex; a non-finite one counts as infinite."""
    error = np.nan_to_num(np.linalg.norm(ref - got, axis=-1), nan=np.inf, posinf=np.inf)
    frame, vertex = np.unravel_index(error.argmax(), error.shape)
    return float(error[frame, vertex]), int(frame), int(vertex)


def _dominant(skin: SkinData, vertex: int) -> str:
    weights = [dict(zip(i, w)).get(vertex, 0.0) for i, w in zip(skin.indices, skin.weights)]
    return skin.links[int(np.argmax(weights))] if max(weights, default=0.0) > 0 else "(unweighted)"


def _unbound(skin: SkinData) -> str | None:
    """Why a mesh cannot be posed: a GLB's singular inverse bind has no bind matrix (NaN in `SkinData`)."""
    singular = any(len(i) and not np.isfinite(b).all() for i, b in zip(skin.indices, skin.link_bind))
    return "a bind matrix is singular" if singular else None


def _skipped(inventory, mesh: str) -> str | None:
    """Why C2a cannot judge ``mesh`` of a file: no skin to compare, or a skinning the verifier does not model."""
    if mesh in inventory.meshes and not inventory.meshes[mesh][2]:
        return "has no skin deformer"
    reasons = [u.split(": ", 1)[1] for u in inventory.unsupported if u.startswith(f"{mesh}: ")]
    return f"uses unsupported {', '.join(reasons)}" if reasons else None


def _c2a_file(case: Case, name: str, path: Path, ref: tuple[list[SkinData], Inventory], tol: float) -> list[Check]:
    evidence, where = _evidence(case), {"rig": case.rig, "clip": case.action, "file": name}
    sampled = np.zeros(1, dtype=int) if name == ZERO else case.frames
    if not len(sampled):
        return [Check("C2a", Status.NOT_RUN, evidence, where=where, note=f"{name}: no frames to compare")]
    try:
        scene = open_scene(path)
        try:
            skinned, inventory, frames = {s.mesh: s for s in scene.skin_data()}, scene.inventory(), scene.frames()
            if sampled.max() >= len(frames):
                return [Check("C2a", Status.FAIL, evidence, where=where,
                              note=f"{name} has {len(frames)} frames, the case samples frame {sampled.max()}")]
            world, names = scene.world(frames[sampled]), scene.names
        finally:
            scene.close()
    except Exception as error:  # noqa: BLE001 - an unreadable stage is NOT RUN, not a crash
        return [Check("C2a", Status.NOT_RUN, evidence, where=where, note=f"{name} ({path.name}) unreadable: {error}")]
    joints = {n: world[:, j] for j, n in enumerate(names)}
    notes, skipped, shown, worst, drawn = [], [], [], (-1.0, {}), []
    for mesh, skin in {s.mesh: s for s in ref[0]}.items():
        why = _skipped(ref[1], mesh) or _skipped(inventory, mesh)
        other = skinned.get(mesh)
        if why:
            skipped.append(f"mesh {mesh} {why}")
        elif _unbound(skin):
            skipped.append(f"mesh {mesh}: {_unbound(skin)} in the reference")
        elif other is None:
            notes.append(f"mesh {mesh} is missing")
        elif (missing := sorted({*skin.links, *other.links} - joints.keys())):
            notes.append(f"mesh {mesh}: no joint named {missing[:3]} in the file")
        elif skin.points.shape != other.points.shape or skin.faces.shape != other.faces.shape \
                or (skin.faces != other.faces).any():
            notes.append(f"mesh {mesh}: topology differs ({len(skin.points)} -> {len(other.points)} vertices)")
        else:
            try:
                want, got = deform(skin, joints), deform(other, joints)
            except np.linalg.LinAlgError as error:
                notes.append(f"mesh {mesh}: a bind matrix is singular ({error})")
                continue
            size, frame, vertex = _worst(want, got)
            shown.append(want)
            drawn.append((skin.faces, want, got))
            if size > worst[0]:
                worst = (size, {"mesh": mesh, "frame": int(sampled[frame]), "vertex": vertex,
                                "joint": _dominant(skin, vertex)})
    for mesh, (_, _, has_skin) in ref[1].meshes.items():
        if not has_skin:
            skipped.append(f"mesh {mesh} has no skin deformer")
    out = []
    _sheets(case, name, drawn, sampled)
    if shown or notes:
        size = max(extent(np.concatenate([m[f] for m in shown])) for f in range(len(sampled))) if shown else 1.0
        value = worst[0] / size if shown and size > 0 else None
        if shown and value is None:
            notes.append("the reference skin has zero extent")
        failed = bool(notes) or (value is not None and (not np.isfinite(value) or value > tol))
        out.append(Check("C2a", Status.FAIL if failed else Status.PASS, evidence, value, tol, where | worst[1],
                         "; ".join(notes)))
    if skipped:
        out.append(Check("C2a", Status.NOT_RUN, evidence, where=where, note=f"{name}: " + "; ".join(skipped)))
    return out


def _sheets(case: Case, stage: str, drawn: list, sampled: np.ndarray) -> None:
    """Sheets of ``stage`` (all its meshes together) at the first sampled frame (standing in for the rest
    pose) and at the worst one. ``drawn`` is ``(faces, want, got)`` per mesh; faces are passed in because
    `sheet` takes the triangles with the vertices."""
    if not drawn or not case.draw_sheets or case.run is None:
        return
    base = np.cumsum([0] + [len(want[0]) for _, want, _ in drawn])
    tris = np.concatenate([faces + b for (faces, _, _), b in zip(drawn, base)])
    want, got = (np.concatenate(side, axis=1) for side in zip(*[(w, g) for _, w, g in drawn]))
    error = np.nan_to_num(np.linalg.norm(want - got, axis=-1), nan=np.inf, posinf=np.inf)
    error /= np.array([extent(f) for f in want])[:, None]
    worst = int(error.max(axis=1).argmax())
    for label, i in (("first", 0), ("worst", worst)):
        if label == "worst" and worst == 0:
            # the first sheet already shows it
            continue
        case.sheets.append(sheet(case, stage, int(sampled[i]), got[i], want[i], error[i], tris,
                                 case.run / "sheets" / f"{stage}_{label}.png"))


def c2a_skin(case: Case, cfg: dict) -> list[Check]:
    """Each stage file's own skin against the reference skin, both driven by the joints read
    from that file; per mesh by name and per vertex by index, as a fraction of rig extent.
    A mesh with no skin, or a skinning the verifier does not model, is NOT RUN, named; a rig
    with no mesh has nothing to compare. Takes no allowances."""
    try:
        skins = reference_skin(case)
        scene = open_scene(case.skin_take)
        try:
            inventory = scene.inventory()
        finally:
            scene.close()
    except Exception as error:  # noqa: BLE001 - an unreadable reference is NOT RUN, not a crash
        return [Check("C2a", Status.NOT_RUN, _evidence(case), note=f"unreadable reference: {error}")]
    if not inventory.meshes:
        return []
    return [c for name, path in case.files.items() for c in _c2a_file(case, name, path, (skins, inventory), cfg["skin_tol"])]


# a node axis shorter than this is scaled to zero
FLAT = 1e-12


@dataclass
class _Joints:
    names: tuple[str, ...]
    parents: np.ndarray
    skeleton: list[bool]
    world: np.ndarray


def _ordered(scene, world: np.ndarray) -> _Joints:
    """The nodes of ``scene`` parents first, as the laws need them: a GLB may store a child before its parent."""
    order = parents_first(scene.parents)
    # place: old index -> new, and -1 for a root
    place = np.append(np.argsort(order), -1)
    return _Joints(tuple(scene.names[j] for j in order), place[np.asarray(scene.parents, dtype=int)[order]],
                   [scene.is_skeleton(int(j)) for j in order], world[:, order])


def _joints(file: Path | Take, pick) -> _Joints:
    """World matrices of every node of ``file`` at the frame numbers ``pick(all frame numbers)``."""
    scene = open_scene(file)
    try:
        return _ordered(scene, scene.world(pick(scene.frames())))
    finally:
        scene.close()


def _bind(file: Path | Take) -> _Joints:
    """The vendor file's bind pose as one frame of world matrices (the first frame's where a node has none)."""
    scene = open_scene(file)
    try:
        return _ordered(scene, scene.bind_or_first()[None])
    finally:
        scene.close()


def _rotation(m: np.ndarray) -> np.ndarray:
    return m[..., :3, :3] / np.linalg.norm(m[..., :3, :3], axis=-2)[..., None, :]


def _gap(a: np.ndarray, b: np.ndarray, names: tuple[str, ...], compare: list[int], skins, size: float,
         frames: np.ndarray) -> dict:
    """Largest difference between two ``(F, J, 4, 4)`` joint sets, each with its frame and where: skin
    vertices (``skins``: the reference skin deformed by each set) and joint positions as a fraction of rig
    extent ``size``, joint world rotations as the largest rotation-matrix element difference."""
    rows = {n: (a[:, j], b[:, j]) for j, n in enumerate(names)}
    vertex = None
    for skin in skins:
        error, frame, v = _worst(deform(skin, {n: r[0] for n, r in rows.items()}),
                                 deform(skin, {n: r[1] for n, r in rows.items()}))
        if vertex is None or error / size > vertex["value"]:
            vertex = {"value": error / size, "mesh": skin.mesh, "vertex": v, "joint": _dominant(skin, v),
                      "frame": int(frames[frame])}
    error, frame, j = _worst(a[:, compare][..., :3, 3], b[:, compare][..., :3, 3])
    joint = {"value": error / size, "joint": names[compare[j]], "frame": int(frames[frame])}
    turn = np.nan_to_num(np.abs(_rotation(a[:, compare]) - _rotation(b[:, compare])).max(axis=(-2, -1)),
                         nan=np.inf, posinf=np.inf)
    frame, j = np.unravel_index(turn.argmax(), turn.shape)
    return {"vertex": vertex, "joint": joint,
            "rotation": {"value": float(turn[frame, j]), "joint": names[compare[j]], "frame": int(frames[frame])}}


def _summary(gap: dict) -> str:
    v, j, r = gap["vertex"], gap["joint"], gap["rotation"]
    return "; ".join(
        ([f"vertices {v['value']:.3g} (mesh {v['mesh']} vertex {v['vertex']} at {v['joint']}, frame {v['frame']})"] if v else [])
        + [f"joints {j['value']:.3g} ({j['joint']}, frame {j['frame']})",
           f"rotations {r['value']:.3g} ({r['joint']}, frame {r['frame']})"])


def _local_scale(world: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """``(N, 3)`` column norms of each node's linear part relative to its parent's, NaN under a singular parent."""
    out = np.full((len(world), 3), np.nan)
    for j, p in enumerate(parents):
        above = np.eye(3) if p < 0 else world[p, :3, :3]
        if np.linalg.norm(above, axis=0).min() >= FLAT:
            out[j] = np.linalg.norm(np.linalg.solve(above, world[j, :3, :3]), axis=0)
    return out


def _flat(names: tuple[str, ...], compare: list[int], world: np.ndarray, finite: bool = True) -> str | None:
    """The first compared joint that ``world`` scales to zero in some frame or, with ``finite``, any joint that is
    not a number there: such a frame has no direction to judge."""
    thin = np.linalg.norm(world[:, compare][..., :3, :3], axis=-2).min(axis=(0, 2)) < FLAT
    found = [names[compare[k]] for k in np.flatnonzero(thin)]
    found += [n for j, n in enumerate(names) if finite and not np.isfinite(world[:, j]).all()]
    return f"{found[0]} is scaled to zero" if found else None


def _rest(case: Case, pose: laws.SourcePose, parents: np.ndarray, size: float, tol: float, evidence,
          rest_pose: Path | None) -> Check:
    """C2b-rest: the rest inputs the laws read (bone lengths of the dataset's rest pose, node scales of the
    asset the file is written onto) against the vendor's own files. They come from the asset, which the
    pipeline wrote, so this is what keeps a wrong asset from moving file and expected together.
    Bone lengths are compared with frame 0 of the vendor's ``rest_pose`` BVH where it names both joints, else with the
    bind; scales stay on the bind, as a BVH holds none, and an unreadable BVH makes the whole line NOT RUN.
    A GLB keeps each node's local scale, not its world one: there the skin joints' local scales are compared, as a ratio."""
    bind = _bind(case.skin_take)
    names, rest, asset = pose.names, pose.rest, pose.placed
    known = [j for j, n in enumerate(names) if n in bind.names]
    if not known:
        return Check("C2b-rest", Status.NOT_RUN, evidence, where={"rig": case.rig, "clip": case.action},
                     note="no joint of the file is named in the vendor bind")
    points = {}
    if rest_pose is not None:
        try:
            vendor = BVH.read(rest_pose).to_animation().slice(0, 1)
            points = dict(zip(vendor.names, vendor.global_positions()[0]))
        except Exception as error:  # noqa: BLE001 - a missing raw file is NOT RUN
            return Check("C2b-rest", Status.NOT_RUN, evidence, where={"rig": case.rig, "clip": case.action},
                         note=f"rest pose unreadable: {error}")
    worst, at, compared, on_bind = -1.0, "", 0, 0
    if pose.local_scale:
        try:
            ours, theirs = _local_scale(asset, parents), _local_scale(bind.world[0], bind.parents)
        except np.linalg.LinAlgError as error:
            return Check("C2b-rest", Status.NOT_RUN, evidence, where={"rig": case.rig, "clip": case.action}, note=f"a node's scale is singular ({error})")
    for j in known:
        p, b = int(parents[j]), bind.names.index(names[j])
        if pose.local_scale:
            # there: False also under a singular parent (NaN)
            there = bind.skeleton[b] & (theirs[b] > 0)
            scale = np.abs(ours[j][there] / theirs[b][there] - 1).max(initial=0.0)
        else:
            scale = np.abs(np.linalg.norm(asset[j, :3, :3], axis=-2) - np.linalg.norm(bind.world[0, b, :3, :3], axis=-2)).max()
        if scale > worst:
            worst, at = float(scale), f"{names[j]} node scale"
        if p < 0:
            continue
        if names[j] in points and names[p] in points:
            reference, against = np.linalg.norm(points[names[j]] - points[names[p]]), rest_pose.name
        elif names[p] in bind.names:
            reference = np.linalg.norm(bind.world[0, b, :3, 3] - bind.world[0, bind.names.index(names[p]), :3, 3])
            against, on_bind = "bind", on_bind + 1
        else:
            continue
        compared += 1
        bone = np.linalg.norm(rest[j, :3, 3] - rest[p, :3, 3])
        if abs(bone - reference) / size > worst:
            worst, at = float(abs(bone - reference) / size), f"{names[j]} bone length {bone:.4g} against {against} {reference:.4g}"
    note = f"worst {at}"
    if rest_pose is not None:
        note += f"; bone lengths against {rest_pose.name}" + (f", {on_bind} of {compared} against the bind" if on_bind else "")
    return Check("C2b-rest", Status.FAIL if not worst <= tol else Status.PASS, evidence, worst, tol,
                 {"rig": case.rig, "clip": case.action}, note)


@dataclass
class _Run:
    """What a stage file is judged with: the pipeline's record, the file's joints, the source clip as a
    ``SourcePose`` in the file's joint order, the reference skins C2b and C3 can model, and ``source``, every node
    of the clip's own file at ``case.source_frames``."""

    record: LossRecord
    file: _Joints
    pose: laws.SourcePose
    skins: list
    skipped: list[str]
    compare: list[int]
    source: _Joints


def _load(case: Case, path: Path) -> _Run | str:
    """The inputs of C2b and C3 for the stage file ``path``, or the reason they cannot be had."""
    try:
        record = loss_record(case)
        glb = is_glb(path)
        if glb and not record.joints:
            return NO_REST
        file = _joints(path, lambda f: f[case.frames])
        asset = _joints(asset_take(record.asset), lambda f: f[:1])
        rest = asset if record.bind_of is None else _bind(case.skin_take)
        source = _joints(case.clip_take, lambda f: case.source_frames)
        skins, inventory = reference_skin(case), _read(case.skin_take).inventory
    except Exception as error:  # noqa: BLE001 - an unreadable file or record is NOT RUN, not a crash
        return f"unreadable: {error}"
    names = file.names
    missing = sorted({n for other in (asset, rest, source) for n in names if n not in other.names})
    if missing:
        return f"the rest asset or the source clip has no node named {missing[:3]}"

    def order(other: _Joints) -> np.ndarray:
        return other.world[:, [other.names.index(n) for n in names]]

    pose = laws.SourcePose(names, file.parents, order(source), order(rest)[0], asset=order(asset)[0], local_scale=glb,
                           held=tuple(n for n in names if n not in record.joints) if glb else ())
    modelled = _modelled(skins, inventory, file)
    return modelled if isinstance(modelled, str) else _Run(record, file, pose, *modelled, source)


def _usable(skins: list[SkinData], inventory: Inventory) -> tuple[list[SkinData], list[str]]:
    """The skins the verifier can pose, and why each other mesh is left out."""
    why = [f"mesh {m} {_skipped(inventory, m)}" for m in {s.mesh for s in skins} if _skipped(inventory, m)]
    modelled = [s for s in skins if not _skipped(inventory, s.mesh)]
    return [s for s in modelled if not _unbound(s)], why + [f"mesh {s.mesh}: {_unbound(s)}" for s in modelled if _unbound(s)]


def _modelled(skins: list[SkinData], inventory: Inventory, file: _Joints) -> tuple[list, list[str], list[int]] | str:
    """The reference skins the verifier models, why the others are skipped, and the joints to compare."""
    usable, skipped = _usable(skins, inventory)
    links = {n for s in usable for n in s.links}
    compare = [j for j, n in enumerate(file.names) if file.skeleton[j] or n in links]
    if not compare or links - set(file.names):
        return f"no joints to compare, or skin links missing from the file: {sorted(links - set(file.names))[:3]}"
    return usable, skipped, compare


def _expected(run: _Run, stages: list[str], params: dict) -> laws.SourcePose | laws.MissingLaw | str:
    """`laws.expected_pose` of ``run``, or why there is none to judge by. A GLB clip may scale a joint to zero, in the
    source, the expected pose or the file; what is not a number in the file alone is left to the comparison, which fails it."""
    def flat(world: np.ndarray, finite: bool = True) -> str | None:
        return _flat(run.file.names, run.compare, world, finite) if run.pose.local_scale else None

    if (why := flat(run.pose.world)):
        return why
    try:
        expected = laws.expected_pose(run.pose, stages, params)
    except np.linalg.LinAlgError as error:
        return f"the loss laws meet a singular matrix ({error})"
    return (None if isinstance(expected, laws.MissingLaw) else flat(expected.world)) or flat(run.file.world, finite=False) or expected


def _size(run: _Run, world: np.ndarray) -> float:
    """Largest extent over frames of the skin (else the compared joints) under ``world``."""
    cloud = [deform(s, {n: world[:, j] for j, n in enumerate(run.file.names)}) for s in run.skins]
    return max(extent(np.concatenate([m[f] for m in cloud]) if cloud else world[f, run.compare][:, :3, 3])
               for f in range(len(world)))


def _bound(file: Path | Take) -> dict[str, np.ndarray]:
    """The bind matrix of each node of ``file`` that has one of its own."""
    scene = open_scene(file)
    try:
        return {n: m for n, m in zip(scene.names, scene.bind_matrices()) if np.isfinite(m).all()}
    finally:
        scene.close()


def _foreign_bind(case: Case, run: _Run, size: float, tol: float) -> dict | None:
    """What the clip's own mesh and bind look like against the reference's, under the same joints, or None within
    ``tol``. Joints are compared in the parent's frame, so a turned hip does not count again below it. Blind spots:
    a difference of at most ``tol``, and, where the meshes cannot be compared, a bind that differs in turn alone."""
    from poseydon.config import load_data  # noqa: PLC0415 - the SDK-free tools stay importable without it

    if run.pose.local_scale:
        # the clips of a GLB share the one skin of the file
        return None
    own, reference = _bound(case.clip_take), _bound(case.skin_take)
    names, places, turns = [], [], []
    for j in run.compare:
        p = int(run.file.parents[j])
        name, above = run.file.names[j], run.file.names[p]
        if p < 0 or not all(n in bind for n in (name, above) for bind in (own, reference)):
            continue
        (at, turn), (there, other) = (
            (_rotation(b[above]).T @ (b[name][:3, 3] - b[above][:3, 3]), _rotation(b[above]).T @ _rotation(b[name]))
            for b in (own, reference))
        names.append(name)
        places.append(np.linalg.norm(at - there))
        turns.append(np.abs(turn - other).max())
    if not names:
        return None
    k, r = int(np.argmax(places)), int(np.argmax(turns))
    joint = {"value": float(places[k] / size), "joint": names[k]}
    rotation = {"value": float(turns[r]), "joint": names[r]}

    theirs = _skins_of(case.clip_take)

    def comparable(skin: SkinData) -> bool:
        other = theirs.get(skin.mesh)
        return (other is not None and other.points.shape == skin.points.shape and np.array_equal(other.faces, skin.faces)
                and set(other.links) <= set(run.source.names) and not _unbound(other))

    vertex = None
    if run.skins and all(comparable(s) for s in run.skins):
        joints = {n: run.source.world[:, j] for j, n in enumerate(run.source.names)}
        worst = [_worst(deform(s, joints), deform(theirs[s.mesh], joints)) for s in run.skins]
        i = int(np.argmax([error for error, _, _ in worst]))
        error, frame, v = worst[i]
        skin = run.skins[i]
        vertex = {"value": error / size, "mesh": skin.mesh, "vertex": v, "joint": _dominant(skin, v),
                  "frame": int(case.frames[frame])}
    if (vertex or joint)["value"] <= tol:
        return None
    # the vendor's name: `clip_fbx` is a copy under another one
    bind = index_takes(load_data(case.data_name), case.rig)[case.action].path.name
    return {"vertex": vertex, "joint": joint, "rotation": rotation, "bind": bind, "reference": case.skin_fbx.name}


def _cut(case: Case) -> dict | None:
    """How many source frames the clip ops' window keeps of the clip's own file, or None where it cuts none."""
    if case.window is None:
        return None
    scene = open_scene(case.clip_take)
    try:
        total = len(frame_numbers(scene))
    finally:
        scene.close()
    kept = len(range(total)[slice(*case.window)])
    return None if kept == total else {"total": total, "kept": kept, "window": list(case.window)}


def _cut_note(cut: dict) -> str:
    return f"source frames: {cut['kept']} of {cut['total']} kept (window {':'.join(map(str, cut['window']))})"


def _judged(gap: dict, cfg: dict) -> tuple[float, bool]:
    """The value and the verdict of a file-against-expected gap: vertices (else joints) and joint positions
    within ``untraced_tol`` of extent, rotations within ``untraced_rot_tol``."""
    value = (gap["vertex"] or gap["joint"])["value"]
    failed = (not value <= cfg["untraced_tol"] or not gap["joint"]["value"] <= cfg["untraced_tol"]
              or not gap["rotation"]["value"] <= cfg["untraced_rot_tol"])
    return value, failed


def c2b_fidelity(case: Case, cfg: dict) -> list[Check]:
    """The returned file's joints against what the pipeline is defined to produce from the user's
    clip: the source, with each lossy stage's law applied (`tools/verify/laws.py`). Untraced error
    (file vs expected) is the verdict: skin vertices and joint positions within ``untraced_tol`` of rig
    extent, joint world rotations within ``untraced_rot_tol``. Traced loss (source vs expected) is
    reported, never judged, with what each law adds on the one before it (``by_stage``; ``node_scale`` is the writer's). Vertices, joints and rotations are reported apart. A stage with no law makes
    it NOT RUN, naming it (``C2b-rest``, which needs no law, still runs). The laws read bone lengths and node scales from the rig's rest asset, which the
    pipeline wrote: ``C2b-rest`` holds the scales to the vendor file's bind, and the bone lengths to the vendor's rest-pose
    BVH where the asset's bones come from one, else to that bind. A floor run (the source clip
    written with no preparation) is expected to equal the source but for the writer's own node scale and
    held joints. Traced loss also names a clip whose own mesh and bind are not the reference's (``foreign_bind``),
    and the source frames the window cuts. Neither is judged."""
    evidence, where = _evidence(case), {"rig": case.rig, "clip": case.action}

    def stop(status: Status, note: str) -> list[Check]:
        return [Check("C2b-untraced", status, evidence, where=where, note=note)]

    path = case.files.get("floor" if case.floor else "4_roundtrip")
    if path is None or not case.data_name:
        return stop(Status.NOT_RUN, "needs a built round trip (its 4_roundtrip file and the rig's records)")
    if not len(case.frames):
        return stop(Status.NOT_RUN, "no frames to compare")
    run = _load(case, path)
    if isinstance(run, str):
        try:
            cut = _cut(case)
        except Exception:  # noqa: BLE001 - the clip file may be the unreadable one: the note stays as it is
            cut = None
        return stop(Status.NOT_RUN, f"{run}; {_cut_note(cut)}" if cut else run)
    file, pose, usable = run.file, run.pose, run.skins
    names, record = file.names, run.record
    stages, params = record.stages, record.params
    if case.floor:
        stages = [s for s in stages if s in ("promote_root", "prune_unskinned")]
        prune = params.get("prune_unskinned")
        if prune:
            roots = [(n, k) for n, k in zip(prune["removed"], prune["kind"]) if k == "root"]
            params = params | {"prune_unskinned": {"removed": [n for n, _ in roots], "kind": [k for _, k in roots]}}
    expected = _expected(run, stages, params)
    if isinstance(expected, str):
        return stop(Status.NOT_RUN, expected)
    try:
        size = _size(run, pose.world if isinstance(expected, laws.MissingLaw) else expected.world)
    except np.linalg.LinAlgError as error:
        return stop(Status.NOT_RUN, f"a bind matrix is singular ({error})")
    if not size > 0:
        return stop(Status.FAIL, "the expected pose has zero extent")
    rest = _rest(case, pose, file.parents, size, cfg["untraced_tol"], evidence, record.rest_pose)
    if isinstance(expected, laws.MissingLaw):
        return [*stop(Status.NOT_RUN, f"no loss law for stage `{expected.stage}`: declare it in tools/verify/laws.py"), rest]
    _sheets(case, f"{path.stem}-vs-expected", [(k.faces, deform(k, {n: expected.world[:, j] for j, n in enumerate(names)}),
                                              deform(k, {n: file.world[:, j] for j, n in enumerate(names)})) for k in usable], case.frames)
    inputs = "bone lengths from the " + ("rest asset" if record.bind_of is None else "vendor bind") \
        + " and node scales from the rest asset"
    out = []
    for check, other in (("C2b-untraced", file.world), ("C2b-traced", pose.world)):
        gap = _gap(other, expected.world, names, run.compare, usable, size, case.frames)
        value, failed = _judged(gap, cfg)
        note = "; ".join([_summary(gap), inputs, *run.skipped])
        if check == "C2b-traced":
            by_stage, before, extra, more = {}, pose.world, [], {}
            try:
                if foreign := _foreign_bind(case, run, size, cfg["untraced_tol"]):
                    by_stage["foreign_bind"] = foreign
            except Exception as error:  # noqa: BLE001 - information only: it must not cost the line
                extra.append(f"foreign_bind not measured: {error}")
            for stage, after in laws.expected_steps(pose, stages, params):
                by_stage[stage] = _gap(before, after.world, names, run.compare, usable, size, case.frames)
                before = after.world
            sources = ", ".join(
                f"{s} {(g['vertex'] or g['joint'])['value']:.3g} (joints {g['joint']['value']:.3g} at {g['joint']['joint']}"
                + (f", mesh and bind of {g['reference']} in place of {g['bind']}, not in the total" if "bind" in g else "")
                + ")" for s, g in by_stage.items())
            if cut := _cut(case):
                more["source_frames"] = cut
                extra.append(_cut_note(cut))
            out.append(Check(check, Status.PASS, evidence, value, where=where | gap | {"by_stage": by_stage} | more,
                             note=f"not judged; by source: {sources}; {''.join(f'{e}; ' for e in extra)}total: {note}"))
        else:
            out.append(Check(check, Status.FAIL if failed else Status.PASS, evidence, value, cfg["untraced_tol"],
                             where | gap, note))
    return [*out, rest]


def _skins_of(path: Path | Take) -> dict[str, SkinData]:
    scene = open_scene(path)
    try:
        return {s.mesh: s for s in scene.skin_data()}
    finally:
        scene.close()


class _Cannot(NamedTuple):
    status: Status
    note: str


def _fitted(path: Path, file: _Joints, skins: list[SkinData], compare: list[int], expected: np.ndarray,
            frames: np.ndarray, cfg: dict):
    """The file's joints against ``expected`` (``(F, J, 4, 4)``, the reference skins' pose) after ONE
    similarity fitted from the expected skin vertices to the file's: ``(gap, value, failed, scale,
    rotation, shift, size)``, or a `_Cannot` where the file cannot be judged."""
    names = file.names
    if not compare:
        return _Cannot(Status.NOT_RUN, "no joints to compare")
    try:
        mine = _skins_of(path)
        odd = [s.mesh for s in skins if s.mesh not in mine or mine[s.mesh].points.shape != s.points.shape
               or set(mine[s.mesh].links) - set(names)]
        if odd:
            return _Cannot(Status.NOT_RUN, f"mesh {odd[:3]} is missing, differs in vertices or links a joint the file lacks (C2a)")
        mesh = [mine[s.mesh] for s in skins]
        wants = [deform(s, {n: expected[:, j] for j, n in enumerate(names)}) for s in skins]
        got = [deform(s, {n: file.world[:, j] for j, n in enumerate(names)}) for s in mesh]
    except Exception as error:  # noqa: BLE001 - an unreadable file or a singular bind is NOT RUN
        return _Cannot(Status.NOT_RUN, f"{type(error).__name__}: {error}")
    want, seen = (np.concatenate([a.reshape(-1, 3) for a in x]) for x in (wants, got))
    if not (np.isfinite(want).all() and np.isfinite(seen).all()):
        return _Cannot(Status.FAIL, "non-finite vertices")
    # One similarity for the whole clip: a per-frame fit would hide a placement error.
    scale, rotation, shift = similarity(want, seen)
    fit = np.eye(4)
    fit[:3, :3], fit[:3, 3] = scale * rotation, shift
    size = max(extent(np.concatenate([w[f] for w in wants]) @ fit[:3, :3].T + shift) for f in range(len(frames)))
    if not size > 0:
        return _Cannot(Status.FAIL, "the expected pose has zero extent")
    gap = _gap(file.world, fit @ expected, names, compare, mesh, size, frames)
    return (gap, *_judged(gap, cfg), scale, rotation, shift, size)


def _placed_sheet(case: Case, label: str, path: Path, file: _Joints, skins: list, expected: np.ndarray,
                  frames: np.ndarray, space: np.ndarray) -> None:
    """Sheets of the file's skin against the reference skin under ``expected`` joints, put in the file's
    frame by the *recorded* ``space`` (no fit), so a file written in the wrong place shows as error."""
    mine = _skins_of(path) if case.draw_sheets else {}
    pose = lambda skin, world: deform(skin, {n: world[:, j] for j, n in enumerate(file.names)})
    _sheets(case, label, [(s.faces, pose(s, expected) @ space[:3, :3].T + space[:3, 3], pose(mine[s.mesh], file.world))
                          for s in skins if s.mesh in mine], frames)


def _placement(space: np.ndarray, scale: float, rotation: np.ndarray, shift: np.ndarray, size: float, cfg: dict,
               where: dict, check: str = "C3-placement") -> Check:
    """The fitted similarity against the recorded ``space``: scale ratio, whole rotation in degrees, offset
    as a fraction of extent, each within its `placement_*` bound."""
    recorded = np.cbrt(abs(np.linalg.det(space[:3, :3])))
    turned = float(np.degrees(Rotation.from_matrix(rotation @ (space[:3, :3] / recorded).T).magnitude()))
    found = {"scale": abs(scale / recorded - 1), "rotation_deg": turned,
             "offset": float(np.linalg.norm(shift - space[:3, 3]) / size)}
    limit = {"scale": cfg["placement_scale_tol"], "rotation_deg": cfg["placement_rotation_deg"], "offset": cfg["placement_offset_tol"]}
    bad = [k for k in found if not found[k] <= limit[k]]
    return Check(check, Status.FAIL if bad else Status.PASS, Evidence.PIPELINE,
                 max(found[k] / limit[k] for k in found), 1.0, where | {"found": found, "limit": limit},
                 "fitted similarity against the recorded `space` (value: worst error over its limit; angle is the whole "
                 "rotation between them)" + (f"; over: {', '.join(bad)}" if bad else ""))


def _c3_stage(case: Case, cfg: dict, name: str, path: Path) -> list[Check]:
    evidence, where = _evidence(case), {"rig": case.rig, "clip": case.action, "file": name}

    def stop(status: Status, note: str) -> list[Check]:
        return [Check("C3-shape", status, evidence, where=where, note=note),
                Check("C3-placement", Status.NOT_RUN, Evidence.PIPELINE, where=where, note="C3-shape did not complete")]

    run = _load(case, path)
    if isinstance(run, str):
        return stop(Status.NOT_RUN, run)
    if not run.skins:
        return stop(Status.NOT_RUN, "no skinned mesh the verifier models: " + "; ".join(run.skipped))
    file, record = run.file, run.record
    stages = [s for s in record.stages if name == "3_model" or s not in record.reduction]
    # A placed file holds the prepared clip, whose bones are rigid (`RigRecord.placement`).
    rigid = {"enforce_rigid": {}}
    if "prune_unskinned" in record.params:
        rigid["prune_unskinned"] = record.params["prune_unskinned"] | {"replayed": False}
    expected = _expected(run, stages, record.params | rigid)
    if isinstance(expected, str):
        return stop(Status.NOT_RUN, expected)
    if isinstance(expected, laws.MissingLaw):
        return stop(Status.NOT_RUN, f"no loss law for stage `{expected.stage}`: declare it in tools/verify/laws.py")
    fitted = _fitted(path, file, run.skins, run.compare, expected.world, case.frames, cfg)
    if isinstance(fitted, _Cannot):
        return stop(*fitted)
    gap, value, failed, scale, rotation, shift, size = fitted
    out = [Check("C3-shape", Status.FAIL if failed else Status.PASS, evidence, value, cfg["untraced_tol"],
                 where | gap, "after one fitted similarity; " + "; ".join([_summary(gap), *run.skipped]))]
    try:
        space = recorded_space(case, name)
    except Exception as error:  # noqa: BLE001 - an unreadable record is NOT RUN, not a crash
        return [*out, Check("C3-placement", Status.NOT_RUN, Evidence.PIPELINE, where=where, note=f"unreadable record: {error}")]
    _placed_sheet(case, f"{name}-vs-expected", path, file, run.skins, expected.world, case.frames, space)
    return [*out, _placement(space, scale, rotation, shift, size, cfg, where)]


def c3_canonical(case: Case, cfg: dict) -> list[Check]:
    """The prepared and model-view exports (written in canonical space) against the source mesh: ONE
    similarity is fitted for the whole clip from the expected skin vertices (the source clip with the
    stage's laws, on the reference skin) to the file's. ``C3-shape`` is the residual, judged on vertices,
    joints and rotations like C2b-untraced; ``C3-placement`` compares the fit with the `space`
    `RigRecord.placement` recorded: scale ratio, rotation in degrees, offset as a fraction of extent. The
    model stage adds the reduction's laws. ``C3-placement`` checks a canonical file against the placement
    recomputed from the record; a wrong record moves 4_roundtrip off the source, which is C2b's catch."""
    wanted = ("2_prepared", "3_model")
    if not any(n in case.files for n in wanted) or not case.data_name or case.floor or not len(case.frames):
        return [Check("C3-shape", Status.NOT_RUN, _evidence(case), note="needs a built round trip's 2_prepared and 3_model files")]
    out = []
    for name in wanted:
        if name in case.files:
            out += _c3_stage(case, cfg, name, case.files[name])
        else:
            out += [Check(c, Status.NOT_RUN, _evidence(case) if c == "C3-shape" else Evidence.PIPELINE,
                          where={"rig": case.rig, "clip": case.action, "file": name}, note=f"the case has no {name} file")
                    for c in ("C3-shape", "C3-placement")]
    return out


_AXIS = {"X": 0, "Y": 1, "Z": 2}


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _zero_pose(case: Case, cfg: dict, rec: ZeroRecord, file: _Joints, skins: list, rotation: np.ndarray | None) -> Check:
    """C4-pose: the declared definition of the rest pose, read off the zero file. Up: the manifest's up axis
    in the vendor rest, carried by C4-mesh's fitted rotation, lands on +Y. Facing: the manifest's pairs, as
    `FaceRestAxis` defines it (forward = up x (right - left), turned by ``extra_yaw_deg``), land on +Z.
    Grounded: the rig's ground mode puts the lowest vertex (mesh) or joint (joints) at y = 0, as a fraction
    of extent. A part the chain does not declare, or the file cannot show, is named and left out."""
    where, world = {"rig": case.rig, "clip": case.action}, file.world[0]
    found, limit, notes = {}, {"up_deg": cfg["zero_facing_deg"], "facing_deg": cfg["zero_facing_deg"],
                               "ground": cfg["zero_ground_tol"]}, []

    def stop(note: str) -> Check:
        return Check("C4-pose", Status.NOT_RUN, Evidence.PIPELINE, where=where, note=note)

    if "up_axis" in rec.stages and rotation is not None:
        up = np.zeros(3)
        up[_AXIS[rec.up_axis[1]]] = 1.0 if rec.up_axis[0] == "+" else -1.0
        found["up_deg"] = _angle(rotation @ up, np.array([0.0, 1.0, 0.0]))
    else:
        notes.append("up not judged: " + ("needs C4-mesh's fit" if "up_axis" in rec.stages else "the chain has no up_axis"))
    if "face_rest_axis" in rec.stages:
        try:
            across = sum(world[file.names.index(r), :3, 3] - world[file.names.index(l), :3, 3] for r, l in rec.facing)
        except ValueError as error:
            return stop(f"facing joint missing from the file: {error}")
        yaw = np.radians(rec.extra_yaw_deg)
        found["facing_deg"] = _angle(np.cross([0.0, 1.0, 0.0], across), np.array([np.sin(yaw), 0.0, np.cos(yaw)]))
    else:
        notes.append("facing not judged: the chain has no face_rest_axis")
    if rec.ground:
        if rec.ground == "mesh":
            cloud = [deform(s, {n: file.world[:, j] for j, n in enumerate(file.names)})[0] for s in skins]
        else:
            cloud = [world[[j for j, n in enumerate(file.names) if n in rec.joints], :3, 3]]
        cloud = np.concatenate(cloud) if cloud else np.zeros((0, 3))
        if not len(cloud):
            return stop(f"ground mode `{rec.ground}`: " + ("no skin the verifier models" if rec.ground == "mesh" else "no prepared joint in the file"))
        found["ground"] = float(abs(cloud[:, 1].min()) / extent(cloud))
        where = where | {"ground_mode": rec.ground}
    else:
        notes.append("ground not judged: the chain has no ground stage")
    if not found:
        return stop("; ".join(notes))
    bad = [k for k in found if not found[k] <= limit[k]]
    return Check("C4-pose", Status.FAIL if bad else Status.PASS, Evidence.PIPELINE, max(found[k] / limit[k] for k in found), 1.0,
                 where | {"found": found, "limit": limit},
                 "pipeline evidence: the manifest's own definition (value: worst error over its limit)"
                 + (f"; over: {', '.join(bad)}" if bad else "") + ("; " + "; ".join(notes) if notes else ""))


def _zero_joints(case: Case, cfg: dict, rec: ZeroRecord, file: _Joints, skins: list) -> Check:
    """C4-joints: the zero file's joint positions against the vendor's rest pose, after ONE fitted similarity, within
    ``untraced_tol`` of extent. The reference is the manifest's `rest_pose` BVH (`independent`), read here on its own,
    or with no `rest_pose` the vendor file's own bind at the joints a skin cluster of the reference skin links
    (`derived`). Joints held by structure are left out.
    Blind spots: it compares positions only, so a rotation error that leaves every joint where it is goes unseen; with
    the bind as reference, the build and this check read the same vendor file with the same reader, so an error of
    `FBX.bind_matrices`, or another clip's file taken as the source, goes unseen."""
    where = {"rig": case.rig, "clip": case.action}
    bind = rec.rest_pose is None
    evidence = Evidence.DERIVED if bind else Evidence.INDEPENDENT
    named = f"the bind pose of {case.skin_take.path.name}" if bind else rec.rest_pose.name
    try:
        if bind:
            take = _bind(case.skin_take)
            links = {n for s in skins for n in s.links}
            names, points = [n for n in take.names if n in links], take.world[0, :, :3, 3]
            points = points[[take.names.index(n) for n in names]]
        else:
            pose = BVH.read(rec.rest_pose).to_animation().slice(0, 1)
            names, points = list(pose.names), pose.global_positions()[0]
    except Exception as error:  # noqa: BLE001 - a missing raw file is NOT RUN
        return Check("C4-joints", Status.NOT_RUN, evidence, where=where, note=f"rest pose unreadable: {error}")
    common = [n for n in file.names if n in names and n not in rec.fixed]
    if len(common) < 4:
        return Check("C4-joints", Status.NOT_RUN, evidence, where=where, note=f"{len(common)} joints shared with {named}")
    want = points[[names.index(n) for n in common]]
    got = file.world[0, [file.names.index(n) for n in common], :3, 3]
    scale, rotation, shift = similarity(want, got)
    error = np.linalg.norm(want * scale @ rotation.T + shift - got, axis=-1)
    size, at = extent(got), int(error.argmax())
    if not size > 0:
        return Check("C4-joints", Status.FAIL, evidence, where=where, note="the zero file has zero extent")
    value = float(error[at] / size)
    return Check("C4-joints", Status.FAIL if not value <= cfg["untraced_tol"] else Status.PASS, evidence, value, cfg["untraced_tol"],
                 where | {"joint": common[at]},
                 f"{len(common)} joints against {named}{'' if bind else ' (the vendor file, unchanged)'}"
                 f" after one fitted similarity (worst {common[at]})")


_FLIPS = [np.diag(d) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]


def _symmetry(case: Case, cfg: dict, file: _Joints | None, skins: list) -> list[Check]:
    """``C4-symmetry-skeleton`` and ``-mesh`` of the zero file, one line per layer the rig declares in `limits.yaml`
    (none declared: no line). Mirror across the plane x = the first skeleton joint's x (the character's middle in
    PoseYdon's frame). Skeleton: each joint against its mirrored partner (`symmetry_sides` names the pairs), position
    as a fraction of the joints' extent and the mirrored world rotation in degrees. Mesh: each mirrored vertex to
    the nearest vertex, as a fraction of the mesh extent. The rotation is blind to a half turn about a local bone axis."""
    from scipy.spatial import cKDTree

    declared, out = cfg.get("limits", {}).get(case.rig, {}), []
    where = {"rig": case.rig, "clip": case.action}
    for layer in ("skeleton", "mesh"):
        if layer not in declared:
            continue
        cid, limit = f"C4-symmetry-{layer}", declared[layer]
        if file is None:
            out.append(Check(cid, Status.NOT_RUN, Evidence.DERIVED, where=where, note=f"needs a built round trip's {ZERO} file"))
            continue
        mirror = np.diag([-1.0, 1.0, 1.0])
        joints = [j for j in range(len(file.names)) if file.skeleton[j]]
        world, centre = file.world[0], file.world[0, joints[0], 0, 3]
        if layer == "skeleton":
            index = {file.names[j]: j for j in joints}
            pairs = [(index[n], index[n.replace(a, b, 1)]) for n in index for a, b in cfg["symmetry_sides"]
                     if a in n and n.replace(a, b, 1) in index]
            if not pairs:
                out.append(Check(cid, Status.NOT_RUN, Evidence.DERIVED, where=where, note="no left/right joint pair by name (`symmetry_sides`)"))
                continue
            left, right = (np.array(i) for i in zip(*pairs))
            size = extent(world[joints, :3, 3])
            moved = world[left, :3, 3] * [-1, 1, 1] + [2 * centre, 0, 0]
            gap = np.linalg.norm(moved - world[right, :3, 3], axis=-1) / size
            turn = _rotation(world[right]).transpose(0, 2, 1) @ mirror @ _rotation(world[left]) @ mirror
            # a Biped's left and right bone frames differ by a half turn about a local axis: the closest of the four counts
            deg = np.degrees(np.arccos(np.clip((np.max([np.trace(turn @ d, axis1=1, axis2=2) for d in _FLIPS], axis=0) - 1) / 2, -1, 1)))
            at, ar = int(gap.argmax()), int(deg.argmax())
            ok = gap[at] <= limit["position"] and deg[ar] <= limit["rotation_deg"]
            out.append(Check(cid, Status.PASS if ok else Status.FAIL, Evidence.DERIVED, float(gap[at]), limit["position"],
                             where | {"pair": [file.names[left[at]], file.names[right[at]]], "rotation_deg": float(deg[ar]),
                                      "rotation_limit_deg": limit["rotation_deg"], "rotation_pair": [file.names[left[ar]], file.names[right[ar]]]},
                             f"{len(pairs)} pairs; position worst {file.names[left[at]]}, rotation worst {deg[ar]:.3g} deg ({file.names[left[ar]]})"))
        else:
            if not skins:
                out.append(Check(cid, Status.NOT_RUN, Evidence.DERIVED, where=where, note="no skinned mesh the verifier models"))
                continue
            cloud = np.concatenate([deform(s, {n: file.world[:, j] for j, n in enumerate(file.names)})[0] for s in skins])
            dist, _ = cKDTree(cloud).query(cloud * [-1, 1, 1] + [2 * centre, 0, 0])
            at = int(dist.argmax())
            out.append(Check(cid, Status.PASS if dist[at] / extent(cloud) <= limit else Status.FAIL, Evidence.DERIVED,
                             float(dist[at] / extent(cloud)), limit, where | {"vertex": at}, f"{len(cloud)} vertices, worst vertex {at}"))
    return out


def c4_zero(case: Case, cfg: dict, run: dict | None = None) -> list[Check]:
    """Identity rotations in PoseYdon's frame (the `5_zero` file) against the rig's reference pose.
    ``C4-mesh`` (`pipeline`): the file's skin under its joints against the same skin under `rest.npz:rest`
    (the rest pose the corpus was built from, in the vendor's space), after ONE fitted similarity, judged like
    `C3-shape`; the vendor skin enters through the fit and C2a holds the file's skin to it. A chain without
    `rest_relative` (`--data unimate`) has no rest at identity: C4-mesh, -placement and -pose are listed in ``run["not_applicable"]`` instead. ``C4-placement`` compares that fit
    with the placement recorded for the zero, like `C3-placement`. ``C4-joints`` is the pose's independent
    leg (see `_zero_joints`). ``C4-pose`` (`pipeline`, the manifest's own definition): up +Y, facing +Z,
    grounded. ``C4-symmetry-skeleton`` and ``-mesh`` (`derived`) exist only for a rig and layer declared in
    `configs/verify/limits.yaml` (`_symmetry`)."""
    where, path = {"rig": case.rig, "clip": case.action}, case.files.get(ZERO)
    if path is None or not case.data_name or case.floor:
        why = f"needs a built round trip's {ZERO} file"
        return [Check(c, Status.NOT_RUN, Evidence.PIPELINE, note=why) for c in ("C4-mesh", "C4-placement", "C4-joints", "C4-pose")] + _symmetry(case, cfg, None, [])

    def stop(check: str, status: Status, note: str, ev=Evidence.PIPELINE) -> Check:
        return Check(check, status, ev, where=where, note=note)

    try:
        rec = zero_record(case)
        file = _joints(path, lambda f: f[:1])
        skins, inventory = reference_skin(case), _read(case.skin_take).inventory
    except Exception as error:  # noqa: BLE001 - an unreadable file or record is NOT RUN
        return [stop(c, Status.NOT_RUN, f"unreadable: {error}") for c in ("C4-mesh", "C4-placement", "C4-joints", "C4-pose")] + _symmetry(case, cfg, None, [])
    modelled = _modelled(skins, inventory, file)
    usable = [] if isinstance(modelled, str) else modelled[0]
    rotation, placement = None, None
    rest = {}
    if "rest_relative" in rec.stages:
        with np.load(rec.rest, allow_pickle=True) as z:
            # a GLB rig's record holds no rest
            rest = {str(n): m for n, m in zip(z["names"], z["rest"])} if "rest" in z.files else None
    if "rest_relative" not in rec.stages:
        mesh = None
    elif isinstance(modelled, str) or not usable:
        mesh = stop("C4-mesh", Status.NOT_RUN, modelled if isinstance(modelled, str) else "no skinned mesh the verifier models: " + "; ".join(modelled[1]))
    elif rest is None:
        mesh = stop("C4-mesh", Status.NOT_RUN, "rest.npz records no rest pose")
    elif (lacking := [n for n in file.names if n not in rest]):
        mesh = stop("C4-mesh", Status.NOT_RUN, f"rest.npz has no node named {lacking[:3]}")
    else:
        links = {n for s in usable for n in s.links}
        held = [j for j in modelled[2] if file.names[j] in rec.fixed and file.names[j] not in links]
        compare = [j for j in modelled[2] if j not in held]
        fitted = _fitted(path, file, usable, compare, np.array([[rest[n] for n in file.names]]), np.zeros(1, dtype=int), cfg)
        if isinstance(fitted, _Cannot):
            mesh = stop("C4-mesh", *fitted)
        else:
            gap, value, failed, scale, rotation, shift, size = fitted
            mesh = Check("C4-mesh", Status.FAIL if failed else Status.PASS, Evidence.PIPELINE, value, cfg["untraced_tol"], where | gap,
                         "after one fitted similarity; " + "; ".join([_summary(gap), *modelled[1]])
                         + (f"; {len(held)} joints held by structure not compared (`RigRecord.fixed`)" if held else ""))
            placement = _placement(rec.space, scale, rotation, shift, size, cfg, where, "C4-placement")
            _placed_sheet(case, f"{ZERO}-vs-rest", path, file, usable, np.array([[rest[n] for n in file.names]]),
                          np.zeros(1, dtype=int), rec.space)
    # by construction: identity is not this chain's rest pose, so no mesh, placement or pose line
    if mesh is None:
        # no rest pose at all: nothing for C4-joints to hold the zero to
        if rec.rest_pose is None:
            not_applicable(run if run is not None else {}, "C4-mesh, C4-placement, C4-pose, C4-joints: the chain has no rest_relative and the manifest no rest_pose, identity is not a rest pose")
            return _symmetry(case, cfg, file, usable)
        not_applicable(run if run is not None else {}, "C4-mesh, C4-placement, C4-pose: the chain has no rest_relative, identity is not a rest pose")
        return [_zero_joints(case, cfg, rec, file, skins)] + _symmetry(case, cfg, file, usable)
    placement = placement or stop("C4-placement", Status.NOT_RUN, "C4-mesh did not complete")
    return [mesh, placement, _zero_joints(case, cfg, rec, file, skins), _zero_pose(case, cfg, rec, file, usable, rotation)] + _symmetry(case, cfg, file, usable)


# C5: sanity of a file that has no reference ---------------------------------------------------

C5 = ("range", "stretch", "area", "bone-distance")
LIMITS = Path("tmp/verify/limits")
# bump with any change to what `_measure` computes: it invalidates every cached limit
LIMITS_VERSION = 5


def _worst_ratio(a: np.ndarray, b: np.ndarray, floor: float) -> float:
    """Largest ``max(a/b, b/a)`` over entries whose ``b`` exceeds ``floor``; non-finite counts as infinite,
    and NaN (not infinite) means there was nothing to measure."""
    keep = b > floor
    if not keep.any():
        return float("nan")
    r = np.nan_to_num(a[..., keep] / b[keep], nan=np.inf, posinf=np.inf)
    return float(np.maximum(r, 1 / np.maximum(r, 1e-300)).max())


def _mesh_ratios(skin: SkinData, world: dict[str, np.ndarray]) -> tuple[float, float, float]:
    """Worst edge stretch, triangle area ratio (both ``max(x, 1/x)``) and change of the vertex-to-dominant-bone
    distance (fraction of the rest mesh's extent) of ``skin`` under ``world`` against its own bind. NaN: nothing to measure."""
    rest = deform(skin, {n: m[None] for n, m in zip(skin.links, skin.link_bind)})[0]
    moved = deform(skin, world)
    size, tri = extent(rest), skin.faces
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)

    def length(p, e):
        return np.linalg.norm(p[..., e[:, 0], :] - p[..., e[:, 1], :], axis=-1)

    def area(p):
        return 0.5 * np.linalg.norm(np.cross(p[..., tri[:, 1], :] - p[..., tri[:, 0], :], p[..., tri[:, 2], :] - p[..., tri[:, 0], :]), axis=-1)

    best, dominant = np.zeros(len(rest)), np.full(len(rest), -1)
    for c, (index, weight) in enumerate(zip(skin.indices, skin.weights)):
        win = weight > best[index]
        best[index[win]], dominant[index[win]] = weight[win], c
    held = dominant >= 0
    # bone: (F, C, 3)
    bone = np.stack([world[n][:, :3, 3] for n in skin.links], axis=1)
    away = np.linalg.norm(moved[:, held] - bone[:, dominant[held]], axis=-1)
    away0 = np.linalg.norm(rest[held] - skin.link_bind[dominant[held], :3, 3], axis=-1)
    change = np.nan_to_num(np.abs(away - away0) / size, nan=np.inf, posinf=np.inf).max() if held.any() else float("nan")
    return (_worst_ratio(length(moved, edges), length(rest, edges), 1e-9 * size),
            _worst_ratio(area(moved), area(rest), 1e-8 * size**2), float(change))


@dataclass
class _Ref:
    """The rig's reference skin as C5 uses it: the meshes the verifier models, why others are left out, and the
    rig's rest extent (the rest mesh, else the bind joints). Limits and files share it, so they share one baseline."""

    skins: list[SkinData]
    why: list[str]
    size: float
    # joint -> its world matrix in the reference's bind pose
    bind: dict[str, np.ndarray]
    # joint -> bone axis in its own frame (towards its children), None for a leaf
    axis: dict[str, np.ndarray | None]
    glb: bool = False
    # joints of a GLB whose bind is scaled to zero: no rest rotation to measure from
    flat: frozenset = frozenset()


def _at_world(skin: SkinData, bind: dict[str, np.ndarray]) -> SkinData:
    """A GLB skin bound where the clip plays it: in its own skin space the rest mesh has another size than the
    moving one, and every stretch ratio would be the armature's scale."""
    world = np.array([bind[n] for n in skin.links]).reshape(-1, 4, 4)
    return replace(skin, link_bind=world, mesh_bind=world @ np.linalg.inv(skin.link_bind))


def _reference(file: Path | Take) -> _Ref:
    scene, glb = open_scene(file), is_glb(_path(file))
    try:
        skins, inventory = scene.skin_data(), scene.inventory()
        bind_world, names, parents = scene.bind_or_first(), scene.names, scene.parents
        bind = bind_world[:, :3, 3]
        skeleton = [i for i in range(len(scene.names)) if scene.is_skeleton(i)] or list(range(len(scene.names)))
    finally:
        scene.close()
    usable, why = _usable(skins, inventory)
    flat = frozenset(n for n, m in zip(names, bind_world) if glb and not np.linalg.norm(m[:3, :3], axis=0).min() >= FLAT)
    if glb:
        why += [f"mesh {s.mesh}: a bind matrix is singular" for s in usable if flat & set(s.links)]
        why += [f"joint {n}: its bind is scaled to zero" for n in names if n in flat]
        usable = [_at_world(s, dict(zip(names, bind_world))) for s in usable if not flat & set(s.links)]
    rest = [deform(s, {n: m[None] for n, m in zip(s.links, s.link_bind)})[0] for s in usable]
    size = extent(np.concatenate(rest)) if rest else extent(bind[skeleton])
    axis = {}
    for j, n in enumerate(names):
        if n in flat:
            axis[n] = None
            continue
        kids = [(np.linalg.inv(bind_world[j]) @ bind_world[c])[:3, 3] for c, p in enumerate(parents) if p == j]
        kids = [k / np.linalg.norm(k) for k in kids if np.linalg.norm(k) > 0]
        mean = np.mean(kids, axis=0) if kids else None
        axis[n] = None if mean is None or not np.linalg.norm(mean) > 1e-9 else mean / np.linalg.norm(mean)
    return _Ref(usable, why, size, {n: bind_world[j] for j, n in enumerate(names)}, axis, glb, flat)


def _unscaled(m: np.ndarray, mirrored: bool = False) -> np.ndarray:
    """``m`` with unit columns; with ``mirrored``, a mirror's x column is negated, which leaves a proper rotation."""
    m = m / np.linalg.norm(m, axis=-2, keepdims=True)
    if mirrored:
        m[..., 0] *= np.where(np.linalg.det(m) < 0, -1.0, 1.0)[..., None]
    return m


def _joint_motion(world: np.ndarray, names, parents, fps: float, ref: _Ref, held=frozenset()) -> dict[str, list[float]]:
    """Per joint of the reference, over every key: its largest swing (degrees of bend off its rest rotation, the part
    that is not a turn about the bone axis), largest |twist| (degrees about the bone axis, from the rest rotation) and
    largest angular speed (degrees per frame at 30 fps). A joint with no bone axis (a leaf) has its whole turn as swing.
    A joint of ``held`` (`RigRecord.fixed`: held by structure, or a removed root) is left out, and one whose parent is held is
    measured against its nearest ancestor that is not, in the file and in the reference alike: a held joint's
    motion would otherwise land on its child. A GLB joint is left out too where a bind it is measured from is scaled to
    zero. A non-finite matrix is infinite."""
    out = {}
    for j, n in enumerate(names):
        if n not in ref.bind or n in held:
            continue
        a = parents[j]
        while a >= 0 and names[a] in held:
            a = parents[a]
        if (a >= 0 and names[a] not in ref.bind) or {n, names[a] if a >= 0 else n} & ref.flat:
            continue
        m = world[:, j] if a < 0 else np.linalg.inv(world[:, a]) @ world[:, j]
        rest = _unscaled((ref.bind[n] if a < 0 else np.linalg.inv(ref.bind[names[a]]) @ ref.bind[n])[:3, :3], ref.glb)
        bad = ~np.isfinite(m).all(axis=(1, 2))
        local = _unscaled(np.where(bad[:, None, None], np.eye(4), m)[:, :3, :3], ref.glb)
        axis = ref.axis[n]
        delta = Rotation.from_matrix(rest.T @ local)
        if axis is None:
            swing, twist = delta.magnitude(), np.zeros(len(local))
        else:
            q = delta.as_quat() * np.where(delta.as_quat()[:, 3:] < 0, -1.0, 1.0)
            theta = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
            swing = (delta * Rotation.from_rotvec(theta[:, None] * axis).inv()).magnitude()
            twist = np.abs(theta)
        step = (Rotation.from_matrix(local[:-1]).inv() * Rotation.from_matrix(local[1:])).magnitude() if len(local) > 1 else np.zeros(1)
        vals = [np.degrees(swing), np.degrees(twist), np.degrees(step) * fps / 30]
        out[n] = [float("inf") if bad.any() else float(v.max()) for v in vals]
    return out


def joint_limits(clip_joints: dict[str, dict[str, list[float]]]) -> dict[str, list[float]]:
    """Per joint, the largest swing, |twist| and speed over the vendor clips. A joint with a non-finite value has none."""
    seen: dict[str, np.ndarray] = {}
    for joints in clip_joints.values():
        for n, v in joints.items():
            seen[n] = np.maximum(seen.get(n, 0.0), v)
    return {n: v.tolist() for n, v in seen.items() if np.isfinite(v).all()}


def _measure(file: Path | Take, n_frames: int | None, ref: _Ref, held=frozenset()) -> dict:
    """``range`` (every key: how far a skeleton joint strays from the skeleton's centroid, as a fraction of the
    reference's rest extent; infinite if any is not a number; a ``held`` joint is left out, the body travelling
    away from a locator the file keeps at rest is `promote_root`'s traced loss) and the worst ``stretch``, ``area`` and ``bone-distance``
    of the REFERENCE skin driven by the file's joints (as C2a does), over ``n_frames`` sampled frames (None: every frame). ``why`` says what is missing."""
    scene = open_scene(file)
    try:
        world, names, parents, fps = scene.world(frame_numbers(scene)), scene.names, scene.parents, scene.fps
        skeleton = [i for i in range(len(names)) if scene.is_skeleton(i)] or list(range(len(names)))
        skeleton = [i for i in skeleton if names[i] not in held] or skeleton
    finally:
        scene.close()
    joints = {n: world[:, j] for j, n in enumerate(names)}
    pos = world[:, skeleton][..., :3, 3]
    reach = np.nan_to_num(np.linalg.norm(pos - pos.mean(axis=1, keepdims=True), axis=-1), nan=np.inf, posinf=np.inf)
    out = {"range": float(reach.max() / max(ref.size, 1e-12)), "joints": _joint_motion(world, names, parents, fps, ref, held)}
    picked = np.arange(len(world)) if n_frames is None else sample_frames(world, n_frames)
    # a large mesh on every frame would not fit in memory
    chunks = [picked[i:i + 16] for i in range(0, len(picked), 16)]
    why, rows = list(ref.why), []
    for skin in ref.skins:
        if set(skin.links) - joints.keys():
            why.append(f"mesh {skin.mesh}: skin links missing from the file: {sorted(set(skin.links) - joints.keys())[:3]}")
            continue
        try:
            rows += [_mesh_ratios(skin, {n: joints[n][chunk] for n in skin.links}) for chunk in chunks]
        except np.linalg.LinAlgError as error:
            why.append(f"mesh {skin.mesh}: a bind matrix is singular ({error})")
    if rows:
        # a mesh with nothing to measure is NaN, and drops out unless every mesh is
        columns = np.array(rows).T
        out |= {k: float("nan") if np.isnan(c).all() else float(np.nanmax(c)) for k, c in zip(C5[1:], columns)}
    elif not why:
        why.append("the reference holds no skinned mesh")
    return out | {"why": why}


def _stamp(take: Take) -> list:
    stat = take.path.stat()
    return [take.path.name, stat.st_size, stat.st_mtime, *([list(take.animation)] if take.animation else [])]


def rig_limits(data_name: str, rig: str, cfg: dict) -> dict:
    """The largest ``range``, edge stretch, triangle area ratio and vertex-to-dominant-bone distance change seen
    across the rig's vendor clips, times ``stretch_margin``: ``derived`` evidence. ``clip_joints`` holds, per clip and joint,
    the swing, |twist| (degrees off the rest rotation) and angular speed (``joints``, added on every return, is their maximum per joint). Each clip's joints drive the rig's
    REFERENCE skin (as C2a does), so the limits and the file under test share one bind and one rest extent; ``n_frames``
    frames are sampled per clip. Cached at ``tmp/verify/limits/<data>/<rig>.json`` under a stamp of `LIMITS_VERSION`,
    ``n_frames``, the margin, the reference file and every clip's name, size and mtime: any change re-measures.
    A GLB rig differs twice. Its limits come from every vendor frame: the file is often a cut of the one vendor clip, so
    its samples fall on other frames. And ``held`` also names what the pipeline does not drive for a generated clip:
    the nodes outside the rig's skeleton and the joints rig cleanup removed.
    A quantity no clip could measure is absent from ``limit``; a clip that cannot drive the skin is named in ``skipped``."""
    from poseydon.config import load_data  # noqa: PLC0415 - the pipeline loads only when this check runs
    from poseydon.export import RigRecord  # noqa: PLC0415 - the pipeline loads only when this check runs

    data = load_data(data_name)
    reference = rig_take(data, rig)
    record = RigRecord.load(Path(data.paths.root), rig, rigs_dir=Path(data.paths.rigs))
    held, n_frames = set(record.fixed), cfg["n_frames"]
    if is_glb(reference.path):
        if not record.rest:
            raise ValueError(NO_REST)
        n_frames = None
        held |= set(open_scene(reference).names) - {str(n) for n in record.rest["names"]}
        held |= {str(n) for n in record.params.get("prune_unskinned", {}).get("removed", ())}
    held = sorted(held)
    clips = sorted(index_takes(data, rig).items())
    stamp = {"version": LIMITS_VERSION, "n_frames": n_frames, "margin": cfg["stretch_margin"],
             "held": held, "reference": _stamp(reference), "clips": [_stamp(t) for _, t in clips]}
    cache = LIMITS / data_name / f"{rig}.json"
    try:
        saved = json.loads(cache.read_text())
        if saved.get("stamp") == stamp:
            return _with_joints(saved, cfg)
    except (OSError, ValueError):
        pass
    ref = _reference(reference)
    seen: dict[str, float] = {}
    clip_joints: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    used = 0
    for action, take in clips:
        try:
            got = _measure(take, n_frames, ref, frozenset(held))
        except Exception as error:  # noqa: BLE001 - a clip that cannot be read gives no limit
            skipped[action] = f"unreadable: {error}"
            continue
        if not np.isfinite(got["range"]):
            skipped[action] = "has keys that are not numbers"
            continue
        if not all(np.isfinite(v).all() for v in got["joints"].values()):
            skipped[action] = "has joint keys that are not numbers"
            continue
        used += 1
        clip_joints[action] = got["joints"]
        if got["why"]:
            skipped[action] = "; ".join(got["why"])
        for k in C5:
            if k in got and np.isfinite(got[k]):
                seen[k] = max(seen.get(k, 0.0), got[k])
    out = {"stamp": stamp, "reference": str(reference.path), "reference_animation": reference.animation, "used": used, "seen": seen,
           "limit": {k: v * cfg["stretch_margin"] for k, v in seen.items()}, "skipped": skipped,
           "held": held, "clip_joints": clip_joints}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2))
    return _with_joints(out, cfg)


def _with_joints(limits: dict, cfg: dict) -> dict:
    """``limits`` with the vendor maximum per joint and the current ``joint_unused_deg`` and ``joint_floor_deg``: the cache
    holds each clip's raw per-joint maxima, so these two can change without re-measuring. ``n_frames``: what the file under test is sampled with."""
    return limits | {"n_frames": cfg["n_frames"], "joint_params": [cfg["joint_unused_deg"], cfg["joint_floor_deg"]], "joints": joint_limits(limits["clip_joints"])}


def c5_sanity(file: Path, rig: str, limits: dict, run: dict | None = None) -> list[Check]:
    """``C5-range``, ``-stretch``, ``-area`` and ``-bone-distance`` of one FBX or GLB against ``rig_limits`` (`derived`:
    the rig's own vendor clips, with a margin), the rig's reference skin driven by the file's joints. A quantity with
    no limit, or that the reference cannot give (no mesh, nothing to measure), is NOT RUN, named; a value that is
    not a finite number within its limit is FAIL. The global worst values only catch gross faults (a flipped limb), not a
    30 degree joint error or a twist; ``C5-bone-distance`` stays quiet on a rigid subtree turn (docs/parallax/pages/user-guide/verification.md)."""
    stamp = hashlib.sha256(json.dumps([limits.get("stamp"), limits.get("joint_params")], sort_keys=True).encode()).hexdigest()[:12]
    where = {"rig": rig, "file": file.name, "limits": stamp}

    def line(k: str, status: Status, note: str, value=None, limit=None, evidence=None) -> Check:
        return Check(f"C5-{k}", status, evidence, value, limit, where, note)

    animation = limits.get("reference_animation")
    reference = Take(Path(limits["reference"]), None if animation is None else tuple(animation))
    try:
        got = _measure(file, limits.get("n_frames", 8), _reference(reference), frozenset(limits.get("held", ())))
    except Exception as error:  # noqa: BLE001 - an unreadable file is NOT RUN
        return [line(k, Status.NOT_RUN, f"unreadable: {error}") for k in (*C5, "joints")]
    out = [_c5_joints(got["joints"], limits, where)]
    # nothing to judge by construction
    if out[0].status is Status.NOT_RUN and out[0].note.startswith("no degree"):
        not_applicable(run if run is not None else {}, "C5-joints: " + out.pop().note)
    for k in C5:
        limit = limits.get("limit", {}).get(k)
        if limit is None or not limit > 0:
            clips = f"{limits.get('used', 0)} usable vendor clips"
            note = f"no limit: {clips}" + (f" ({'; '.join(sorted(set(limits['skipped'].values()))[:2])})" if limits.get("skipped") else "")
            out.append(line(k, Status.NOT_RUN, note))
        elif k not in got or np.isnan(got[k]):
            out.append(line(k, Status.NOT_RUN, "nothing to measure on the reference skin" + (": " + "; ".join(got["why"]) if got["why"] else "")))
        else:
            ok = got[k] <= limit
            out.append(line(k, Status.PASS if ok else Status.FAIL,
                            f"limit: the largest of {limits['used']} vendor clips x margin" + ("" if np.isfinite(got[k]) else "; not a finite number")
                            + (f"; left out: {'; '.join(got['why'])}" if got["why"] else ""),
                            got[k], limit, Evidence.DERIVED))
    return out


def _c5_joints(found: dict, limits: dict, where: dict) -> Check:
    """``C5-joints``: JUDGES only the degrees of freedom (a joint's swing, |twist| or speed) whose vendor maximum is below
    ``joint_unused_deg``: FAIL when the file exceeds ``joint_floor_deg``; the value is the worst judged value/floor. Every
    other one is only reported in the note (worst ratio over the vendor maximum). Held joints are not measured (`_joint_motion`).
    Blind spot: a bend or twist on a degree of freedom the rig uses is unseen."""
    bound = limits.get("joints", {})
    unused, floor = limits["joint_params"]
    parts = ("swing", "twist", "speed")
    # judged: from the vendor limits, not the file
    todo = [(j, i) for j, m in bound.items() for i in range(3) if m[i] < unused]
    if not todo:
        return Check("C5-joints", Status.NOT_RUN, None, where=where,
                     note=f"no degree of freedom is unused by the {limits['used']} vendor clips, so nothing to judge")
    judged = {(j, parts[i]): found[j][i] / floor for j, i in todo if j in found}
    absent = [(j, parts[i]) for j, i in todo if j not in found]
    reported = {(j, c): v[i] / bound[j][i] for j, v in found.items() if j in bound
                for i, c in enumerate(parts) if bound[j][i] >= unused}
    key = lambda kv: np.inf if np.isnan(kv[1]) else kv[1]  # noqa: E731 - NaN counts as the worst
    missing = len({j for joints in limits["clip_joints"].values() for j in joints} - found.keys())
    unknown = len(found.keys() - bound.keys())
    tail = f"; {unknown} file joints are in no used vendor clip" * bool(unknown) + f"; {missing} reference joints are missing from the file" * bool(missing)
    seen = ""
    if reported:
        (rj, rp), rv = max(reported.items(), key=key)
        seen = f"; reported, not judged: worst {rv:.3g} x the vendor maximum ({rj} {rp}) over {len(reported)} used quantities"
    if absent:
        joint, part = absent[0]
        return Check("C5-joints", Status.FAIL, Evidence.DERIVED, None, 1.0, where | {"joint": joint, "part": part},
                     f"{len(absent)} judged quantities are on joints missing from the file (first: {joint} {part})" + seen + tail)
    (joint, part), worst = max(judged.items(), key=key)
    return Check("C5-joints", Status.PASS if worst <= 1 else Status.FAIL, Evidence.DERIVED, float(worst), 1.0, where | {"joint": joint, "part": part},
                 f"worst of {len(judged)} judged quantities (vendor maximum below {unused} deg) over {floor} deg" + seen + tail)


def c5_stability(file: Path, record, prepared, data, cfg: dict) -> Check:
    """Read ``file`` (the clip on the user's rig) back as the pipeline reads a vendor clip, prepare it again with the
    rig's recorded chain, and compare with ``prepared`` (the generator's clip: the model view, or the prepared rig)
    after ONE fitted similarity, as a fraction of extent against ``stability_tol``: `face_axis` re-turns each clip to
    +Z, so the two agree only up to a similarity. `pipeline` evidence: the reference itself went through the pipeline.
    Blind spots: joint positions only (a rotation that leaves positions in place is unseen), and bone lengths, which
    reading restores from the rest asset."""
    from poseydon.build.prepare import similarity  # noqa: PLC0415 - the pipeline loads only when this check runs
    from poseydon.build.sources import SOURCES  # noqa: PLC0415 - the pipeline loads only when this check runs
    from poseydon.core.skeleton import SkeletonManifest, resolve  # noqa: PLC0415 - the pipeline loads only when this check runs
    from poseydon.features.reduce import apply_reduction  # noqa: PLC0415 - the pipeline loads only when this check runs
    from scripts.build_fbx_cache import read  # noqa: PLC0415 - the pipeline loads only when this check runs

    where = {"rig": record.rig, "file": file.name}

    def line(status: Status, note: str, value=None) -> Check:
        return Check("C5-stability", status, Evidence.PIPELINE, value, cfg["stability_tol"], where, note)

    try:
        manifest = SkeletonManifest.load(record.rigs_dir / record.rig / "manifest.yaml")
        source = SOURCES.build(data.source)
        # Couples to `FbxCache` internals (`_rest_offsets` primes the rig from the real cache, `cache` is then pointed
        # at a temp npz of the file, whose empty `source` skips the staleness check): a refactor of it turns this NOT RUN.
        source._rest_offsets(data, manifest)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / record.rig).mkdir()
            np.savez(Path(tmp) / record.rig / "stable.npz", **(read(file, take_animations(file)) | {"source": np.array("")}))
            source.cache = Path(tmp)
            clip = source.clip(data, manifest, "stable").anim
        again, _ = record.chain.apply(clip, resolve(manifest, clip.names), record.params)
        model = tuple(prepared.names) == record._model_names
        want = record.expand(prepared if model else apply_reduction(prepared, record.reduction))
    except Exception as error:  # noqa: BLE001 - a file that cannot be prepared again is NOT RUN, not a crash
        return line(Status.NOT_RUN, f"could not prepare the file again: {type(error).__name__}: {error}")
    if again.n_frames != want.n_frames:
        return line(Status.FAIL, f"{again.n_frames} frames after preparing again, {want.n_frames} expected")
    common = [n for n in want.names if n in again.names]
    if len(common) < 4:
        return line(Status.NOT_RUN, f"{len(common)} joints in common")
    a = again.global_positions()[:, [again.names.index(n) for n in common]]
    b = want.global_positions()[:, [want.names.index(n) for n in common]]
    scale, rotation, shift = similarity(a.reshape(-1, 3), b.reshape(-1, 3))
    error = np.nan_to_num(np.linalg.norm(a * scale @ rotation.T + shift - b, axis=-1), nan=np.inf, posinf=np.inf)
    size = extent(b.reshape(-1, 3))
    if not size > 0:
        return line(Status.FAIL, "the expected clip has zero extent")
    value = float(error.max() / size)
    at = np.unravel_index(error.argmax(), error.shape)
    return line(Status.PASS if value <= cfg["stability_tol"] else Status.FAIL,
                f"{len(common)} joints after one fitted similarity (worst {common[at[1]]}, frame {at[0]})", value)


def _c6_gap(file: Path | Take, frames: np.ndarray, blender: Path) -> tuple[float, str, float, float] | str:
    """The worst vertex gap between the SDK's (a GLB: PoseYdon's) skin of ``file`` at frame numbers ``frames`` and Blender's
    evaluated vertices (``blender``: `blender_read.py`'s .npz), as a fraction of extent after one similarity
    for the whole file, with the fit's scale ratio to the file's unit factor and its shift as a fraction of
    extent; or why they cannot be compared (a failure: a dropped mesh, a lost skin)."""
    scene = open_scene(file)
    try:
        skins, world, names, unit = scene.skin_data(), scene.world(frames), scene.names, scene.inventory().unit_cm / 100
    finally:
        scene.close()
    if not skins:
        return "the file has no skinned mesh"
    joints = {n: world[:, j] for j, n in enumerate(names)}
    with np.load(blender) as z:
        theirs = {m: z[m] for m in z["names"]}
    ours = []
    for skin in skins:
        got = theirs.get(skin.mesh)
        if got is None:
            return f"Blender dropped mesh {skin.mesh}"
        sdk = deform(skin, joints)
        if got.shape != sdk.shape:
            return f"mesh {skin.mesh}: {'PoseYdon' if is_glb(_path(file)) else 'SDK'} (F, V) = {sdk.shape[:2]}, Blender (F, V) = {got.shape[:2]}"
        ours.append((skin.mesh, sdk, got))
    a, b = (np.concatenate([o[i].reshape(-1, 3) for o in ours]) for i in (1, 2))
    scale, rotation, shift = similarity(a, b)
    error, size = np.linalg.norm(scale * a @ rotation.T + shift - b, axis=-1), max(extent(a.reshape(len(frames), -1, 3)[f]) for f in range(len(frames)))
    if not np.isfinite(error).all() or size <= 0:
        return "non-finite vertices or zero extent"
    # shift is in Blender's units, extent in the file's
    move = float(np.linalg.norm(shift) / (unit * size))
    return float(error.max() / size), f"fitted scale {scale:.5g} (file's units: {unit:.5g}), shift {move:.3g} of extent", float(scale / unit - 1), move


def c6_second_reader(case: Case, cfg: dict) -> list[Check]:
    """Blender's evaluated vertices of each file the pipeline wrote against the SDK's (a GLB: PoseYdon's own reader's), one similarity per
    file (units, axes), `independent`. The fit is judged too: its scale must match the file's unit factor and its
    shift stay within `blender_tol` of extent, so it cannot absorb a real resize or move. A mesh Blender drops is
    FAIL; a skin it loses shows only as a vertex gap; no Blender output is NOT RUN. The vendor file's gap is in the note only: Blender's importer disagrees with the SDK on it.
    Every line is a side check (`Check.side`): it keeps its status and never enters the verdict."""
    out = []
    for name, path in case.files.items():
        where = {"rig": case.rig, "clip": case.action, "file": name}
        blender = None if case.run is None else case.run / "blender"
        npz = None if blender is None else blender / f"{name}.npz"
        if npz is None or not npz.is_file():
            error = None if blender is None else blender / f"{name}.error"
            # the import raised: not a quiet skip
            failed = error is not None and error.is_file()
            out.append(Check("C6", Status.FAIL if failed else Status.NOT_RUN, Evidence.INDEPENDENT, where=where,
                             note=f"{name}: " + (f"Blender import failed: {error.read_text()}" if failed else "no Blender output: run tools/verify/blender_read.py")))
            continue
        try:
            scene = open_scene(path)
            try:
                numbers = scene.frames()
            finally:
                scene.close()
            sampled = np.zeros(1, dtype=int) if name == ZERO else case.frames
            if not len(sampled) or sampled.max() >= len(numbers):
                out.append(Check("C6", Status.NOT_RUN, Evidence.INDEPENDENT, where=where, note=f"{name}: no frames to compare"))
                continue
            got = _c6_gap(path, numbers[sampled], npz)
        except Exception as error:  # noqa: BLE001 - an unreadable file is not a pass
            got = f"unreadable: {error}"
        if isinstance(got, str):
            out.append(Check("C6", Status.FAIL, Evidence.INDEPENDENT, where=where, note=f"{name}: {got}"))
        else:
            tol = cfg["blender_tol"]
            out.append(Check("C6", Status.PASS if got[0] <= tol and abs(got[2]) <= tol and got[3] <= tol else Status.FAIL,
                             Evidence.INDEPENDENT, got[0], tol, where, f"{name}: {got[1]}"))
    vendor = None if case.run is None or "file" in case.files else case.run / "blender" / "1_source.npz"
    if out and vendor is not None and vendor.is_file():
        try:
            got = _c6_gap(case.clip_take, case.source_frames, vendor)
            seen = got if isinstance(got, str) else f"{got[0]:.3g}"
        except Exception as error:  # noqa: BLE001 - the vendor file's reading is information only
            seen = f"unreadable ({error})"
        out[0].note += f"; vendor file 1_source, information only: {seen}. Blender's importer disagrees with the SDK on vendor files; see findings"
    # the owner's ruling: Blender's reading is a second opinion, the source decides
    for check in out:
        check.side = True
    return out
