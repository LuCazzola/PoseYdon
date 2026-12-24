"""The data round trip, on every prepared clip of one dataset.

    raw source --(stage 1, on disk)--> prepared clip --reduce--> model view
        model view --expand--> prepared clip                   (reduction leg)
        model view --features--> --fk--> model view            (features leg)
        prepared --invert each stage--> unprepared             (preparation leg)
        model view --poseydon.api.export--> BVH file                (export leg)

Each leg is checked on its own, so a failure names the step that broke: the
reduction, one preparation stage by name, the features, or the written file.
The file is then compared against the RAW SOURCE: the one reference the
pipeline did not produce. It is read through the dataset's own `source:` (a
BVH file, or an FBX cache: Truebones' vendor FBX or UniMate's) and cut to the frames the clip kept
(`clip_params[action]["frames"]["window"]`); what only a BVH has (CHANNELS, the
OFFSET block) is asserted for `bvh_files` alone.

`test_round_trip_mesh` closes the same loop in the rig's mesh format, FBX or GLB:
what animators use. FBX needs the Autodesk FBX SDK (`uv sync --group fbx`) and
is skipped without it; GLB needs nothing.
`test_prepared_clip_restores` closes the loop in memory: `RigRecord.prepare`, then `RigRecord.restore`.
One test per clip, so `-k Camel` or `-k Camel/bite` narrows the probe:

    uv run pytest -q tests/test_roundtrip.py --dataset truebones

What is asserted is what the round trip promises (docs/parallax/pages/user-guide/round-trip.md):
structure exact, root trajectory exact, every observable world rotation exact,
every kept joint where the source has it (the clip's own joint translation,
which `EnforceRigid` drops and records per clip, included). A joint below a still one swings with it, and
the swing is computed from the recorded constant. What it loses by
design is not asserted: the locator chain above a
promoted root and its dead subtree (constant pose), and the root's own
rotation where the reduction folded a joint into it (a joint it drops comes
back at its constant rotation). A joint `prune_unskinned` removed below a kept one
comes back where the source has it, from the clip's record: its position is
asserted, its world rotation is not (`test_round_trip_mesh` judges that on a GLB).
One with no kept joint above it, a removed root included, comes back from the record
too: its world position and rotation are asserted, in the BVH and in a GLB. An FBX
holds a removed root at the asset's transform: nothing is asserted of it there.
A record of an older corpus holds no translations: there the position is asserted
only to the bound `_pruned_tolerance` states, and that of a joint with no kept joint
above it is not. The features leg
checks both rotation layouts; only `rot6d_joint` brings every joint's own
rotation back (`rot6d_bone` has no slot for a leaf's).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from poseydon.api import export
from poseydon.build.run import chain_for

from poseydon.build.corpus import rest_action, rig_cache
from poseydon.build.index import CorpusIndex
from poseydon.build.pipeline import BuildConfig, build_skeleton
from poseydon.build.prepare import REST_MESH, RigEvidence, RigTransform
from poseydon.build.sources import SOURCES
from poseydon.config import CorpusConfig, SampleConfig, load
from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.registry import entry_of
from poseydon.core.rotations import QUAT_IDENTITY, quat_between, quat_inverse, quat_mul, rotation_part, unmirrored
from poseydon.core.skeleton import SkeletonManifest, contact_defaults, resolve
from poseydon.export.rig import RigRecord
from poseydon.features import extract_features, reconstruct
from poseydon.features.reduce import (
    COLLAPSE,
    DROP,
    apply_reduction,
    invert_reduction,
    load_still,
    reduction_layout,
)
from poseydon.ingest.align import rotate_rig
from poseydon.io.bvh import BVH
from poseydon.training.build import build_dataset
from tools.verify import laws
from tools.verify.case import loss_record

# A BVH file stores Euler angles, so a write/read cycle is exact only to their float64 round off.
POS_TOL = 1e-5  # fraction of the rig's extent
EXACT_TOL = 1e-9  # same, for legs that never touch a file
# FBX keys are float32, and their rounding adds up along a chain: Anaconda's
# 27-joint spine reaches 1.35e-5 in its tip's frame. Any real error is far larger.
FBX_TOL = 1e-4
ROT_TOL_DEG = 1e-3
#: Removed joints whose position is not checked where the clip's record holds no translations, with the measured cause.
PRUNED_SKIP: dict[tuple[str, str], str] = {
    ("Scorpion2", "jt_Tail10_C"): (
        "its removed parent jt_Tail09x_C holds 2.61 deg off its bind rotation in every clip "
        "(pruning measures the turn from frame 0, not from bind), which moves it 0.36 "
        "against a 0.285 bound"
    ),
}

#: A prepare stage of the user's own, lifting every clip far above any rig's height, and a clip
#: filter of the user's own, dropping one action.
LIFT = 1000.0
USER_MODULE = '''
import dataclasses
from typing import ClassVar

from poseydon.build.clips import CLIP_OPS, ClipOp
from poseydon.build.prepare import PrepareStage


@dataclasses.dataclass(frozen=True)
class Lift(PrepareStage):
    name: ClassVar[str] = "lift"
    height: float

    def fit(self, anim, resolved):
        return {"height": self.height}

    def apply(self, anim, params, sign=1.0):
        translations = anim.translations.copy()
        translations[:, 0, 1] += sign * params["height"]
        return dataclasses.replace(anim, translations=translations)

    def invert(self, anim, params):
        return self.apply(anim, params, -1.0)


@CLIP_OPS.register("drop_action")
class DropAction(ClipOp):
    name = "drop_action"

    def __init__(self, action: str) -> None:
        self.action = action

    def windows(self, anim, clip_id):
        return "the user's filter" if clip_id.endswith(f"-{self.action}") else [(0, anim.n_frames, 1)]
'''


def pytest_generate_tests(metafunc):
    if "clip" not in metafunc.fixturenames:
        return
    dataset = metafunc.config.getoption("--dataset")
    # The clips training reads: the index's (a one-frame rest pose is left out of it).
    root = Path("data") / dataset
    clips = sorted(root / json.loads(line)["path"] for line in (root / "index.jsonl").read_text().splitlines() if line)
    metafunc.parametrize(
        "clip", clips, ids=[f"{p.parent.name}/{p.stem}" for p in clips]
    )


_records: dict[tuple[str, str], RigRecord] = {}
_configs: dict = {}


def _config(dataset: str):
    """`configs/build.yaml` for this dataset (`--data <dataset>`)."""
    if dataset not in _configs:
        _configs[dataset] = load(CorpusConfig, "build", ["--data", dataset])
    return _configs[dataset]


def _record(corpus: Path, rig: str, layout: str = "rot6d_joint") -> RigRecord:
    if (rig, layout) not in _records:
        _records[rig, layout] = RigRecord.load(corpus, rig, layout=layout)
    return _records[rig, layout]


_sources: dict = {}


def _raw_source(dataset: str, manifest: SkeletonManifest, action: str, window=None):
    """The raw clip as its source gives it, cut to the frames the prepared clip kept.

    Returns the `SourceClip` (its `channels` are the file's, BVH only) with its
    animation windowed to ``(start, stop, step)``; no window is the whole clip."""
    data = _config(dataset).data
    if dataset not in _sources:
        _sources[dataset] = SOURCES.build(data.source)
    try:
        clip = _sources[dataset].clip(data, manifest, action)
    except ValueError as error:
        pytest.fail(f"{manifest.name}/{action}: the source cannot read this clip: {error}")
    if window is not None:
        start, stop, step = (int(x) for x in window)
        a = clip.anim
        clip = replace(clip, anim=replace(
            a, rotations=a.rotations[start:stop:step], translations=a.translations[start:stop:step],
            fps=a.fps / step,
        ))
    return clip


def _pruned_tolerance(source, pruned: set[int]) -> dict[int, tuple[int, float]]:
    """For each joint `prune_unskinned` removed that has a kept ancestor: the nearest
    kept one k, and how far the vector from k to the joint may sit from the
    (rigid) source's, in world units. The bound is for a clip's record without
    ``translations`` (a corpus prepared by an older version); with them the joint
    comes back exactly and only k is used (`_pruned_off`).

    Measured from k, not the world origin: a kept joint's position is only as exact
    as its chain's translations, which `EnforceRigid` drops by design, so the
    source is made rigid the same way before comparing (translation replaced by
    offset). Without ``translations`` a removed joint above a kept one comes back
    at its bind pose, motionless; the only freedom left is the turn of the removed joints between k and it. Each
    such joint a is removed only if it turns less than 2 degrees from its first
    frame, and turning a point at distance d by 2 degrees moves it 2 d sin(1 deg),
    with d the distance from a to j in the source's frame 0. The bound is that
    sum over the removed ancestors of j. A removed joint whose parent is kept has
    bound 0. What this cannot excuse (a control bone that moves far) goes in
    `PRUNED_SKIP` by name, with the measured cause.
    """
    pos = source.global_positions()[0]
    turn = 2 * np.sin(np.radians(1.0))
    parents = source.parents
    out = {}
    for j in pruned:
        total, a = 0.0, int(parents[j])
        while a in pruned:
            total += turn * np.linalg.norm(pos[j] - pos[a])
            a = int(parents[a])
        if a >= 0:
            out[j] = (a, total)
    return out


def _pruned_off(record: RigRecord, action: str, source, positions: np.ndarray, pruned: set[int], extent: float) -> list[str]:
    """One message per joint of ``pruned`` that ``positions`` puts off the source, seen from its nearest kept ancestor.

    A clip's record with ``translations`` replays the joint exactly: it is held to the source's own positions, bound 0,
    and a joint with no kept ancestor (a removed root, or one with only removed joints above it) to its place in the world.
    Without them, to the rigid source's within `_pruned_tolerance`, and `PRUNED_SKIP` applies; a joint with no kept
    ancestor is not judged."""
    exact = "translations" in record.clip_params[action].get("prune_unskinned", {})
    want = (source if exact else source.as_rigid_body(joint_translation="drop")).global_positions()
    names, off, below = source.names, [], _pruned_tolerance(source, pruned)
    for j, (k, bound) in below.items():
        if exact:
            bound = 0.0
        elif (record.rig, names[j]) in PRUNED_SKIP:
            continue
        miss = np.linalg.norm((positions[:, j] - positions[:, k]) - (want[:, j] - want[:, k]), axis=-1).max()
        # A NaN is off too: `>` is False for it.
        if not miss <= bound + POS_TOL * extent:
            off.append(f"`{names[j]}` {miss:.2e} from `{names[k]}`'s frame (bound {bound:.2e})")
    for j in sorted(pruned - below.keys()) if exact else ():
        miss = np.linalg.norm(positions[:, j] - want[:, j], axis=-1).max()
        if not miss <= POS_TOL * extent:
            off.append(f"`{names[j]}` {miss:.2e} off the source")
    return off


def _extent(positions: np.ndarray) -> float:
    """The rig's size: its joints' widest spread over the clip. Frame 0 alone can be degenerate (every
    joint of Objaverse's 983be011... starts on one point and spreads to 2.9 units)."""
    return float(np.ptp(positions, axis=-2).max())


def _chain(parents: np.ndarray, j: int) -> list[int]:
    """``j`` and every node above it."""
    out = [j]
    while parents[out[-1]] >= 0:
        out.append(int(parents[out[-1]]))
    return out


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = quat_mul(quat_inverse(a), b)
    return np.degrees(2 * np.arccos(np.clip(np.abs(d[..., 3]), 0.0, 1.0)))


def _assert_same_world(got, want, tol: float, what: str, skip=()) -> None:
    """World positions agree to `tol` of the rig's extent; the message names the joint.

    Joints named in `skip` are not compared. The same joints in another order
    compare by name (re-applying `bfs_order` puts them in BFS order again)."""
    assert sorted(got.names) == sorted(want.names), f"{what}: joints differ"
    a, b = got.global_positions()[:, [got.names.index(n) for n in want.names]], want.global_positions()
    err = np.linalg.norm(a - b, axis=-1).max(axis=0) / np.ptp(b[0], axis=0).max()
    err[[j for j, name in enumerate(want.names) if name in skip]] = 0.0
    worst = int(err.argmax())
    assert err[worst] <= tol, f"{what}: `{want.names[worst]}` off by {err[worst]:.2e} of extent"


def _unprepare(anim, record, params):
    """``anim`` back through every preparation stage, last first."""
    for stage in reversed(record.chain.stages):
        anim = stage.invert(anim, params[stage.name])
    return anim


def test_round_trip(clip: Path, tmp_path, request):
    dataset = request.config.getoption("--dataset")
    corpus = Path("data") / dataset
    rig, action = clip.parent.name, clip.stem
    record = _record(corpus, rig)
    manifest_rig = SkeletonManifest.load(corpus / "rigs" / rig / "manifest.yaml")
    clip_source = _raw_source(dataset, manifest_rig, action, record.clip_params[action].get("frames", {}).get("window"))
    source = clip_source.anim
    is_bvh = _config(dataset).data.source.type == "bvh_files"

    # The model's view, read the way training reads it (data/dataset.py).
    prepared = RigidBodyAnimation.load(clip).as_rigid_body(joint_translation="drop")
    model = apply_reduction(prepared, record.reduction)

    # Reduction leg: expanding the model view puts every joint back where the prepared clip had it, world-exact,
    # not rotation-exact (a folded joint's rotation stays on its coincident parent). A still joint comes back at its
    # rig's constant rotation, which a clip holds only to the dataset's `drop_still` degrees: checked to that.
    config = _config(dataset)
    manifest = SkeletonManifest.load(corpus / "rigs" / rig / "manifest.yaml", contact_defaults(config.data.labels.contact))
    with np.load(corpus / "rigs" / rig / "skeleton.npz", allow_pickle=True) as data:
        still = load_still(data)
    # The still joints that were dropped (`still` names something else further down). Their constant is the first frame of the
    # rig's first clip (`still_joints`): checked here, since the export leg expects what it gives.
    constants = {op.name: still[op.name] for op in record.reduction.ops if op.kind == DROP and op.name in still}
    if constants:
        first = RigidBodyAnimation.load(min(clip.parent.glob("*.npz"))).as_rigid_body(joint_translation="drop")
        for name, constant in constants.items():
            turned = float(_angle_deg(first.rotations[0, first.names.index(name)], constant))
            assert turned <= ROT_TOL_DEG, f"`{name}`: the recorded constant is {turned:.3f} deg off the rig's first clip"
    expanded = invert_reduction(model, record.reduction)
    _assert_same_world(expanded, prepared, EXACT_TOL, "reduction leg", skip=still)
    held = sorted({prepared.names.index(n) for n in still} | {prepared.names.index(op.name) for op in record.reduction.ops if op.kind == DROP})
    if held:
        turned = _angle_deg(prepared.rotations[:, held], expanded.rotations[:, held]).max(axis=0)
        degrees = next((r.degrees for r in record.reduction_rules if r.name == "drop_still"), 0.0)
        worst = int(turned.argmax())
        assert turned[worst] <= degrees + ROT_TOL_DEG, (
            f"reduction leg: `{prepared.names[held[worst]]}` comes back {turned[worst]:.3f} deg off its own rotation")
    # A fold loses its parent's own world rotation, so it may only target the root.
    folded = [op.parent for op in record.reduction.ops
              if op.kind == COLLAPSE and prepared.parents[prepared.names.index(op.parent)] >= 0]
    assert not folded, f"reduction leg: folded into non-root {folded[:3]}, losing its rotation"

    # Features leg: extracting and rebuilding (the model as identity) gives the model view back, up to the root's
    # XZ (features are root-invariant there) and a velocity block's lost last frame, both by design. Both rotation
    # layouts are checked, the dataset's and the other, so switching `schema:` can't break recovery unnoticed.
    schema = list(config.features.blocks)
    swap = {"rot6d_joint": ["rot6d_bone"], "rot6d_bone": ["rot6d_joint", "heading"], "heading": []}
    for names in (schema, [m for n in schema for m in swap.get(n, [n])]):
        layout = reduction_layout(names)
        view = apply_reduction(prepared, _record(corpus, rig, layout).reduction)
        features, spec = extract_features(view, resolve(manifest, view.names), names)
        _, rebuilt = reconstruct("fk", features, spec, view)
        want = view.global_positions()[: len(features)]
        got = rebuilt.global_positions()
        scale = np.ptp(want[0], axis=0).max()
        shift = want[0, 0] - got[0, 0]
        assert abs(shift[1]) <= POS_TOL * scale, f"features leg ({layout}): root height did not come back"
        shift[1] = 0.0
        err = np.abs(got + shift - want).max() / scale
        assert err <= POS_TOL, f"features leg ({layout}): joints off by {err:.2e} of extent"
        # Every rotation that orients something comes back: under `rot6d_joint` every joint's, leaves included;
        # under `rot6d_bone` every joint with a child (its reduction keeps the leaf carrying a parent's rotation,
        # so the only leaves left are zero-length and orient nothing).
        if layout == "rot6d_bone":
            made = [n for j, n in enumerate(view.names) if j not in view.parents
                    and prepared.names.index(n) in prepared.parents and n not in still]
            assert not made, f"features leg ({layout}): reduction made {made[:3]} leaves, losing their rotation"
        else:
            # Only still joints may drop: every joint, leaves included, has a slot for its rotation, and a mesh
            # source's leaf (Bear's `NPC_*Arm2_ForearmTwist2`) turns its skin.
            dropped = [op.name for op in _record(corpus, rig, layout).reduction.ops
                       if op.kind == DROP and op.name not in still]
            assert not dropped, f"features leg ({layout}): reduction dropped joints {dropped[:3]}, losing their rotation"
        held = [j for j in range(view.n_joints) if layout == "rot6d_joint" or j in view.parents]
        turn = quat_mul(quat_inverse(view.rotations[: len(features), held]), rebuilt.rotations[:, held])
        angle = np.degrees(2 * np.arccos(np.clip(np.abs(turn[..., 3]), 0.0, 1.0))).max()
        assert angle <= ROT_TOL_DEG, f"features leg ({layout}): a joint rotation off by {angle:.2e} deg"

    # Preparation leg: undo the stages one at a time with the recorded
    # parameters, and check that re-applying each reproduces its input.
    params = record.params_for(action)
    unprepared = expanded
    for stage in reversed(record.chain.stages):
        undone = stage.invert(unprepared, params[stage.name])
        _assert_same_world(
            stage.apply(undone, params[stage.name]), unprepared, EXACT_TOL,
            f"preparation leg: `{stage.name}`",
        )
        unprepared = undone

    # Later-clip leg: the source clip handed over on its own, on a bind of its own, prepared with what the corpus
    # recorded lands on the corpus's skeleton and pose. Clip-scoped stages refit, so compared in the root's frame.
    def in_root(anim):
        rotations, translations = anim.rotations.copy(), anim.translations.copy()
        rotations[:, 0], translations[:, 0] = QUAT_IDENTITY, 0.0
        return replace(anim, rotations=rotations, translations=translations)

    later = record.prepare(replace(source, offsets=1.5 * source.offsets))
    _assert_same_world(in_root(later), in_root(prepared), POS_TOL, "later-clip leg")

    # Export leg: back onto the user's rig, through a real file. It must hold
    # what the preparation leg unprepared in memory, then match the source.
    model.save(tmp_path / "model.anim.npz")
    export(tmp_path / "model.anim.npz", corpus, rig, tmp_path / "out.bvh", representation="source", facing_from=action)
    back = BVH.read(tmp_path / "out.bvh")
    _assert_same_world(
        back.to_animation(), unprepared, POS_TOL,
        "export leg: the file differs from the in-memory unprepared clip "
        "(BVH writer or RigRecord)",
    )

    assert back.names == source.names, "export leg: joint names differ from the source"
    np.testing.assert_array_equal(back.parents, source.parents, "export leg: hierarchy differs")
    if is_bvh:
        assert back.channels == clip_source.channels, "export leg: CHANNELS layout differs"
    assert back.rotations.shape == source.rotations.shape, "export leg: frame count differs"
    assert back.fps == pytest.approx(source.fps), "export leg: frame time differs"

    src_pos, src_rot = source.global_transforms()
    back_pos, back_rot = back.to_animation().global_transforms()
    extent = _extent(src_pos)
    if is_bvh:   # the OFFSET block
        np.testing.assert_allclose(
            back.offsets, source.offsets, rtol=0, atol=POS_TOL * extent,
            err_msg="export leg: OFFSET block differs from the source",
        )
    else:
        # The source is the reader's view of an FBX (`FbxCache`), so check the
        # reader itself against the SDK's world matrices: a joint whose FBX
        # local translation never leaves its rest offset sits where the FBX puts it.
        data = _config(dataset).data
        start, stop, step = (int(x) for x in record.clip_params[action]["frames"]["window"])
        with np.load(Path(data.source.cache) / rig / f"{action}.npz") as cached:
            node = [str(n) for n in cached["names"]]
            fbx_world = cached["world"][start:stop:step][:, [node.index(n) for n in source.names]]
        fbx_world[..., :3, :3] = rotation_part(unmirrored(fbx_world[..., :3, :3]))   # the reader's convention
        local = np.linalg.inv(fbx_world[:, np.maximum(source.parents, 0)]) @ fbx_world
        still = np.abs(local[..., :3, 3] - source.offsets).max(axis=0).max(axis=-1) <= POS_TOL * extent
        still[0] = True   # the root: its world position is its translation
        miss = np.linalg.norm(src_pos[:, still] - fbx_world[:, still][..., :3, 3], axis=-1).max() / extent
        assert miss <= POS_TOL, f"source: the FBX reader puts joints {miss:.2e} of extent off the FBX"

    # Joints the round trip drops by design: the locator chain above a promoted
    # root and its dead subtree, then whatever the reduction removed.
    promote = record.params["promote_root"] if any(st.name == "promote_root" for st in record.chain.stages) else None
    root = int(promote["n_removed"]) if promote else 0
    locators = set(range(root)) | ({int(i) for i in promote["dead_indices"]} if promote else set())
    # Reduction names joints on the promoted rig, so map them back by name.
    names = source.names
    ops = record.reduction.ops
    removed = {names.index(op.name) for op in ops if op.kind == DROP}
    removed |= {names.index(op.parent) for op in ops if op.kind == COLLAPSE}
    # Joints `prune_unskinned` removed: they come back from the clip's record, and are checked apart (`_pruned_off`).
    prune = record.params.get("prune_unskinned", {})
    pruned = {names.index(str(n)) for n in prune.get("removed", ())}
    removed |= pruned
    # `prune_unskinned` also takes off the roots above the real one (`kind` root),
    # the unimate counterpart of the locator chain `promote_root` strips.
    above = {names.index(str(n)) for n, kind in zip(prune.get("removed", ()), prune.get("kind", ())) if kind == "root"}
    locators |= above
    if above:   # the one joint left under them
        root = next(j for j in range(len(names)) if j not in pruned and int(source.parents[j]) in above | {-1})

    err = np.linalg.norm(back_pos[:, root] - src_pos[:, root], axis=-1).max() / extent
    assert err <= POS_TOL, f"export leg: root `{source.names[root]}` off by {err:.2e} of extent"

    # In a BVH a leaf has no rotation channels, so its rotation is observable only through its children; an FBX or
    # GLB source gives every node one.
    has_child = np.zeros(len(names), dtype=bool)
    has_child[source.parents[source.parents >= 0]] = True
    checked = [
        j for j in range(len(names))
        if (has_child[j] or not is_bvh) and j not in locators and j not in removed
    ]
    angles = _angle_deg(src_rot[:, checked], back_rot[:, checked]).max(axis=0)
    worst = int(angles.argmax())
    assert angles[worst] <= ROT_TOL_DEG, (
        f"export leg: `{source.names[checked[worst]]}` world rotation off by "
        f"{angles[worst]:.4f} deg"
    )

    # A removed joint is where the source has it: seen from its nearest kept ancestor, or in the world without one.
    off = _pruned_off(record, action, source, back_pos, pruned, extent)
    assert not off, f"export leg: removed joints off the source: {'; '.join(off)}"
    # One with no kept ancestor turns as the source does too, where the clip's record replays it.
    if not is_bvh and "translations" in record.clip_params[action].get("prune_unskinned", {}):
        tops = sorted(pruned - _pruned_tolerance(source, pruned).keys())
        angles = _angle_deg(src_rot[:, tops], back_rot[:, tops]).max(axis=0)
        # `not <=`: a NaN is off too
        off = [f"`{names[j]}` {angle:.4f} deg" for j, angle in zip(tops, angles) if not angle <= ROT_TOL_DEG]
        assert not off, f"export leg: removed joints turned off the source: {'; '.join(off)}"

    # The clip's own joint translation comes back (`EnforceRigid`'s record), so every kept joint is where the source has it,
    # but for the swing of a still joint: by design it comes back at its constant, and what hangs below it turns with it.
    # The swing is the prepared clip with the constants put in, against the prepared clip, both taken back through the stages.
    held_still = prepared.rotations.copy()
    for name, constant in constants.items():
        held_still[:, prepared.names.index(name)] = constant
    as_was = _unprepare(prepared, record, params)
    swing = _unprepare(replace(prepared, rotations=held_still), record, params).global_positions() - as_was.global_positions()
    expected_pos = src_pos + swing[:, [as_was.names.index(n) for n in names]]
    kept = [j for j in range(len(names)) if j not in locators and j not in pruned]
    miss = np.linalg.norm(back_pos[:, kept] - expected_pos[:, kept], axis=-1).max(axis=0) / extent
    worst = int(miss.argmax())
    assert miss[worst] <= POS_TOL, f"export leg: `{names[kept[worst]]}` off its place by {miss[worst]:.2e} of extent"


def test_prepared_clip_restores(clip: Path, request):
    """What `RigRecord.prepare` returns goes straight back through `RigRecord.restore`, its joints in any order."""
    dataset = request.config.getoption("--dataset")
    corpus = Path("data") / dataset
    rig, action = clip.parent.name, clip.stem
    record = _record(corpus, rig)
    manifest = SkeletonManifest.load(corpus / "rigs" / rig / "manifest.yaml")
    window = record.clip_params[action].get("frames", {}).get("window")
    raw = _raw_source(dataset, manifest, action, window).anim
    prepared = record.prepare(raw)

    def assert_source_rig(got):
        assert got.names == raw.names, "joint names differ from the source"
        np.testing.assert_array_equal(got.parents, raw.parents, "hierarchy differs from the source")
        assert got.n_frames == raw.n_frames, "frame count differs from the source"

    # Without `facing_from` the clip takes the rig-level facing by design, so positions are not compared.
    assert_source_rig(record.restore(prepared))
    back = record.restore(prepared, facing_from=action)
    assert_source_rig(back)
    # A removed root is held where `restore` replays none: with no record, or one of another frame count.
    assert record.held(raw.n_frames) == record.fixed
    assert record.held(raw.n_frames + 1, action) == record.fixed

    names = raw.names
    pruned = {names.index(str(n)) for n in record.params.get("prune_unskinned", {}).get("removed", ())}
    kept = [j for j, name in enumerate(names) if j not in pruned and name not in record.fixed]
    raw_pos, back_pos = raw.global_positions(), back.global_positions()
    extent = _extent(raw_pos)
    diff = back_pos - raw_pos
    whole = _raw_source(dataset, manifest, action).anim
    if window is not None and tuple(int(x) for x in window) != (0, whole.n_frames, 1):
        # `prepare` refits the clip-scoped stages on the cut clip, and some `clips:` ops (`max_length`,
        # `trim_static`) cut after stage 1 fitted them: the two are one translation apart.
        diff = diff - diff[0, kept[0]]
    miss = np.linalg.norm(diff[:, kept], axis=-1).max(axis=0) / extent
    worst = int(miss.argmax())
    assert miss[worst] <= POS_TOL, f"`{names[kept[worst]]}` off the source by {miss[worst]:.2e} of extent"

    # A removed joint is where the source has it: seen from its nearest kept ancestor, or in the world without one.
    off = _pruned_off(record, action, raw, back_pos, pruned, extent)
    assert not off, f"removed joints off the source: {'; '.join(off)}"

    # Deepest last, siblings reversed: another order of the same joints.
    order = sorted(range(prepared.n_joints), key=lambda j: (len(_chain(prepared.parents, j)), -j))
    parents = [order.index(int(prepared.parents[j])) if prepared.parents[j] >= 0 else -1 for j in order]
    shuffled = replace(
        prepared, rotations=prepared.rotations[:, order], translations=prepared.translations[:, order],
        offsets=prepared.offsets[order], parents=np.array(parents, dtype=np.int32),
        names=tuple(prepared.names[j] for j in order))
    again = record.restore(shuffled, facing_from=action)
    assert again.names == names, "joint names differ from the source"
    _assert_same_world(again, back, EXACT_TOL, "restore of the joints in another order")

    with pytest.raises(ValueError, match="neither the model view nor the prepared rig"):
        record.restore(replace(prepared, names=("renamed", *prepared.names[1:])))


def test_stage1_survives_a_broken_rig(request, tmp_path):
    """Stage 1 over two rigs, one of them unreadable (`Ghost`, a manifest with no
    source): the other is still written, and the broken one is named in the warnings.
    The chain ends on a stage of the user's own and the ``clips:`` group on a filter of the
    user's own (`USER_MODULE`), both registered from a module outside the library that the
    run knows only through ``--custom_imports``. The three paths are set apart, and stage 2 and
    training run on the result: each reads and writes where its path says. Export then reads the rig records
    from `paths.rigs` (`--rigs-dir`) and restores a clip as the default build does, and the `ground`
    stage finds a rest mesh under the corpus root it is given. A corpus built with `--out-root`
    exports the same bytes with no `--rigs-dir`, its manifest and `preproc.npz` copied from `paths.rigs`."""
    dataset = request.config.getoption("--dataset")
    (tmp_path / "user_stages.py").write_text(USER_MODULE)
    data = _config(dataset).data
    chain = [*map(entry_of, data.prepare), {"type": "lift", "height": LIFT}]
    rigs = Path("data") / dataset / "rigs"
    rig = sorted(p.name for p in rigs.iterdir() if p.is_dir())[0]
    loaded = SkeletonManifest.load(rigs / rig / "manifest.yaml")
    gone = sorted(a for a in SOURCES.build(data.source).actions(data, loaded) if a != rest_action(loaded))[0]
    filters = [{"type": "drop_action", "action": gone}, *map(entry_of, data.clips)]
    text = (rigs / rig / "manifest.yaml").read_text()
    manifests, index = tmp_path / "manifests", tmp_path / "meta" / "index.jsonl"
    for name, manifest in ((rig, text), ("Ghost", text.replace(f"skeleton: {rig}", "skeleton: Ghost"))):
        (manifests / name).mkdir(parents=True)
        (manifests / name / "manifest.yaml").write_text(manifest)
    if (rigs.parent / "cache").is_dir():   # rest assets are found under `paths.root`
        (tmp_path / "cache").symlink_to((rigs.parent / "cache").resolve())
    # Overrides go before `--rigs`: its nargs='*' takes an `--x=y` holding a space as a rig name (#28).
    paths = [f"--data.paths.root={tmp_path}", f"--data.paths.rigs={manifests}", f"--data.paths.index={index}"]
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    run = subprocess.run(
        [sys.executable, "scripts/process_dataset_truebones.py", "--data", dataset, *paths,
         "--custom_imports", "user_stages", f"--data.prepare={json.dumps(chain)}",
         f"--data.clips={json.dumps(filters)}", "--rigs", "Ghost", rig],
        capture_output=True, text=True, check=False, env=env,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    clips = sorted((tmp_path / "clips" / rig).glob("*.bvh"))
    assert clips, run.stdout[-2000:]
    assert "- Ghost: " in run.stdout, run.stdout[-2000:]
    assert RigTransform.load(manifests / rig / "preproc.npz").chain[-1] == chain[-1]
    assert not (tmp_path / "rigs").exists(), "stage 1 wrote rig files under paths.root, not paths.rigs"
    for path in clips:
        assert (BVH.read(path).translations[:, 0, 1] > LIFT / 2).all(), f"{path.name}: the user's stage did not run"
    assert f"{gone}.bvh" not in {p.name for p in clips}, f"{gone}: the user's filter did not run"
    assert json.loads((tmp_path / "dropped.json").read_text())[f"{rig}-{gone}"] == "drop_action: the user's filter"
    built = subprocess.run(
        [sys.executable, "scripts/build_features.py", "--data", dataset, *paths, "--custom_imports", "user_stages",
         f"--data.prepare={json.dumps(chain)}", f"--data.clips={json.dumps(filters)}", "--rigs", rig],
        capture_output=True, text=True, check=False, env=env,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    assert index.is_file(), "stage 2 wrote no index at paths.index"
    assert not (tmp_path / "index.jsonl").exists(), "stage 2 wrote the index under paths.root, not paths.index"
    assert not (tmp_path / "rigs").exists(), "stage 2 wrote rig files under paths.root, not paths.rigs"
    for name in ("skeleton.npz", "stats.npz"):
        assert (manifests / rig / name).is_file(), f"stage 2 wrote no {name} under paths.rigs"
    trained = build_dataset(load(SampleConfig, "sample", [
        "--data", dataset, f"--data.paths.root={tmp_path}", f"--data.paths.rigs={manifests}",
        f"--data.paths.index={index}", "--data.filter.blacklist.files=[]", "--conditioners", "[]"]))
    written = {r.clip_id for r in CorpusIndex.load(index).records}
    assert written and {r.clip_id for r in trained.records} == written, "training read another index than stage 2 wrote"
    trained[0]   # stats.npz is read from paths.rigs here; the manifest and skeleton.npz were read when it was built
    # Export reads the rig's records from paths.rigs and restores the clip as the default build does.
    action = clips[0].stem
    outs = {}

    def run_export(name, clips_root, corpus, *extra):
        outs[name] = tmp_path / f"{name}.bvh"
        done = subprocess.run(
            [sys.executable, "-c", "import sys; from poseydon.cli import main; sys.exit(main(sys.argv[1:]))",
             "export", str(clips_root / "clips" / rig / f"{action}.npz"), "--corpus", str(corpus), "--rig", rig,
             "--out", str(outs[name]), "--representation", "source", "--custom_imports", "user_stages", *extra],
            capture_output=True, text=True, check=False, env=env,
        )
        assert done.returncode == 0, f"export ({name}): {done.stderr[-2000:]}"

    run_export("apart", tmp_path, tmp_path, "--rigs-dir", str(manifests))
    run_export("default", rigs.parent, rigs.parent)
    apart, default = (BVH.read(outs[n]).to_animation().global_positions() for n in ("apart", "default"))
    extent = np.ptp(default[0], axis=0).max()
    np.testing.assert_allclose(apart, default, rtol=0, atol=POS_TOL * extent,
                               err_msg="export from paths.rigs differs from the default build's")
    # A corpus built with `--out-root` is a whole corpus: export needs no `--rigs-dir`.
    whole = tmp_path / "whole"
    built = subprocess.run(
        [sys.executable, "scripts/build_features.py", "--data", dataset, "--out-root", str(whole), "--rigs", rig],
        capture_output=True, text=True, check=False,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    run_export("whole", rigs.parent, whole)
    assert outs["whole"].read_bytes() == outs["default"].read_bytes(), "export from --out-root differs from the default's"
    copied = whole / "rigs" / rig
    for name in ("manifest.yaml", "preproc.npz"):
        assert (copied / name).read_bytes() == (rigs / rig / name).read_bytes(), f"--out-root holds another {name}"
    # A build into the folder the rigs are read from copies no file onto itself, and copies from `paths.rigs`.
    with (copied / "manifest.yaml").open("a") as file:
        file.write("# edited\n")
    from_whole = load(CorpusConfig, "build", ["--data", dataset, f"--data.paths.rigs={whole / 'rigs'}"])
    build_skeleton(BuildConfig.from_config(from_whole, out=whole), rig)
    assert (copied / "manifest.yaml").read_text().endswith("# edited\n"), "the copy did not come from paths.rigs"
    build_skeleton(BuildConfig.from_config(_config(dataset), out=whole), rig)
    assert (copied / "manifest.yaml").read_bytes() == (rigs / rig / "manifest.yaml").read_bytes(), "a stale copy stayed"
    # `ground: mesh` finds the rest mesh under paths.root, though the manifest sits under paths.rigs.
    mesh_root = tmp_path / "mesh_root"
    named = replace(SkeletonManifest.load(manifests / rig / "manifest.yaml"), ground=None, rest_pose="rest.bvh")
    rest = SOURCES.build(data.source).rest(data, loaded)
    joints = rest.global_positions()[0]
    floor = float(joints[:, 1].min() - 0.5 * np.ptp(joints, axis=0).max())
    vertices = np.vstack([joints, [[joints[0, 0], floor, joints[0, 2]]]])
    rig_cache(mesh_root, rig).mkdir(parents=True)
    # a manifest with no rest_pose (the rig rests at its bind) has its mesh cached as "bind_pose"
    for rest_pose, cached in (("rest.bvh", "rest.bvh"), (None, "bind_pose")):
        np.savez(rig_cache(mesh_root, rig) / REST_MESH, rest_pose=np.array(cached),
                 names=np.array(rest.names), joints=joints, vertices=vertices)
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # a fallback to the lowest joint warns
            stage = chain_for([{"type": "ground", "mode": "mesh"}], None, mesh_root).stages[0]
            height = stage.fit(rest, resolve(replace(named, rest_pose=rest_pose), rest.names))["height"]
        assert abs(float(height) - floor) <= POS_TOL * np.ptp(joints, axis=0).max(), "ground: mesh missed the rest mesh under paths.root"
    with pytest.warns(UserWarning, match="was made for bind_pose, not rest.bvh"):
        stage.fit(rest, resolve(named, rest.names))


def test_up_axis(request, tmp_path):
    """A rig authored Z-up and declared `up_axis: +Z` prepares to the same clip
    as its Y-up original, and inverts back to its own Z-up convention.

    The corpus is all Y-up, so this turns one real rig to Z-up to exercise
    `UpAxis`. Every kept joint below the root is first made to translate, which
    the prepared clip drops (`EnforceRigid`) and the inverted one must put back.
    """
    dataset = request.config.getoption("--dataset")
    corpus, data = Path("data") / dataset, _config(dataset).data
    rig = sorted(p.name for p in (corpus / "rigs").iterdir() if p.is_dir())[0]
    manifest = SkeletonManifest.load(corpus / "rigs" / rig / "manifest.yaml")
    source = SOURCES.build(data.source)
    rest = source.rest(data, manifest)
    clip = source.clip(data, manifest, next(a for a in source.actions(data, manifest) if a != rest_action(manifest))).anim
    chain = chain_for(data.prepare, source.rest_channels(data, manifest))
    # A stage that decides from the whole rig (`prune_unskinned`) gets what stage 1 gives it.
    uses = any(stage.uses_evidence for stage in chain.stages)
    clips = tuple(c.anim for c in source.clips(data, manifest)) if uses else ()
    skin = source.skin(data, manifest) if uses else None

    def prepare(man, rest, clip, turn):
        evidence = RigEvidence(tuple(turn(c) for c in clips), skin)
        rig_params = chain.fit_rig(turn(rest), resolve(man, rest.names), evidence=evidence)
        return chain.apply(turn(clip), resolve(man, clip.names), rig_params)

    # Every joint the chain keeps below the root stretches, as a raw Rat tail or Goat spine does.
    kept = prepare(manifest, rest, clip, lambda a: a)[0].names
    t = np.linspace(0.0, 2 * np.pi, clip.n_frames)[:, None]
    stretch = [0.2 * np.linalg.norm(clip.offsets[j]) * np.sin(t + j) if n in kept[1:] else 0 * t for j, n in enumerate(clip.names)]
    clip = replace(clip, translations=clip.translations + np.stack(stretch, axis=1))

    to_z = quat_between(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    want, want_params = prepare(manifest, rest, clip, lambda a: a)
    dropped = [n for n in clip.names if n not in kept]
    restored = chain.invert(want, want_params)
    _assert_same_world(restored, clip, EXACT_TOL, f"{rig}: a clip's own joint translation restored", dropped)
    BVH.from_animation(restored, leaf_rotations=True).write(tmp_path / "restored.bvh")
    _assert_same_world(BVH.read(tmp_path / "restored.bvh").to_animation(), clip, POS_TOL, f"{rig}: restored BVH", dropped)
    got, got_params = prepare(replace(manifest, up_axis="+Z"), rest, clip, lambda a: rotate_rig(a, to_z))
    _assert_same_world(got, want, EXACT_TOL, f"{rig}: Z-up prepared")
    _assert_same_world(
        chain.invert(got, got_params), rotate_rig(chain.invert(want, want_params), to_z),
        EXACT_TOL, f"{rig}: Z-up inverted",
    )


def test_offsets_fitted_on_the_clips(request, tmp_path):
    """`enforce_rigid` with `joint_translation: fit` takes each joint's offset from the rig's clips: a constant
    distance between the clips and the rest pose leaves the prepared clip, and a supplied clip still comes back.

    One joint is planted at `rest offset + shift` in every clip. One long clip holds it elsewhere and one-frame
    clips hold the rest pose, so a statistic over all frames, or one that counts the poses, gives another offset.
    """
    dataset = request.config.getoption("--dataset")
    corpus, data = Path("data") / dataset, _config(dataset).data
    source = SOURCES.build(data.source)
    manifests = (SkeletonManifest.load(p) for p in sorted((corpus / "rigs").glob("*/manifest.yaml")))
    manifest = next((m for m in manifests if len(source.actions(data, m)) >= 4), None)
    assert manifest is not None, f"no rig of {dataset} has 4 actions or more, and one odd clip decides a median of two"
    rig = manifest.name
    rest, skin, channels = source.rest(data, manifest), source.skin(data, manifest), source.rest_channels(data, manifest)
    clips = sorted((c for c in source.clips(data, manifest) if c.anim.n_frames > 1), key=lambda c: c.action)
    assert len(clips) > 2, f"{rig}: {len(clips)} readable clips of two frames or more, and one odd clip decides a median of two"
    action, resolved = clips[0].action, resolve(manifest, rest.names)

    def chain_with(**fields):
        entries = map(entry_of, data.prepare)
        return chain_for([{**e, **fields} if e["type"] == "enforce_rigid" else e for e in entries], channels)

    default, chain = chain_with(joint_translation="drop"), chain_with(joint_translation="fit")
    plain = default.fit_rig(rest, resolved, evidence=RigEvidence(tuple(c.anim for c in clips), skin))
    kept = default.apply(rest, resolved, plain)[0].names
    lengths = np.linalg.norm(rest.offsets, axis=-1)
    name = next(n for j, n in enumerate(rest.names) if n in kept[1:] and rest.names[rest.parents[j]] in kept
                and lengths[j] > 1e-3 * lengths[1:].mean())
    j = rest.names.index(name)
    shift = 0.3 * lengths[j] * np.array([0.6, 0.0, 0.8])

    def plant(anim, offset):
        translations = anim.translations.copy()
        translations[:, j] = offset
        return replace(anim, translations=translations)

    *held, odd = [c.anim for c in clips]
    held = [plant(anim, rest.offsets[j] + shift) for anim in held]
    poses = [rest.slice(0, 1)] * (len(clips) + 1)
    times = sum(c.n_frames for c in (*held, *poses)) // odd.n_frames + 1
    odd = plant(odd, rest.offsets[j] - 2 * shift)
    odd = replace(odd, rotations=np.tile(odd.rotations, (times, 1, 1)), translations=np.tile(odd.translations, (times, 1, 1)))
    evidence, planted = RigEvidence((*held, odd, *poses), skin), held[0]
    tolerance = EXACT_TOL * _extent(planted.global_positions())
    assert np.linalg.norm(shift) > 1000 * tolerance, f"{rig}: the plant on `{name}` is too small to see"

    def constant(prepared, params):
        return np.linalg.norm(params["enforce_rigid"]["dropped"].mean(axis=0)[prepared.names.index(name)])

    # Off: the clip stands `shift` from its own skeleton.
    off = default.apply(planted, resolved, default.fit_rig(rest, resolved, evidence=evidence))
    np.testing.assert_allclose(constant(*off), np.linalg.norm(shift), rtol=0, atol=tolerance)

    # On: through the file a corpus keeps, as stage 1 writes it.
    rig_params = chain.fit_rig(rest, resolved, evidence=evidence)
    prepared, params = chain.apply(planted, resolved, rig_params)
    assert constant(prepared, params) <= tolerance, f"{rig}: `{name}` still stands off its fitted offset"
    np.testing.assert_allclose(
        np.linalg.norm(prepared.offsets[prepared.names.index(name)]) / params["scale"]["factor"],
        np.linalg.norm(rest.offsets[j] + shift), rtol=0, atol=tolerance, err_msg="the fitted offset is not the planted one")
    own = {s.name: params[s.name] if s.scope == "clip" else {k: params[s.name][k] for k in s.clip_keys}
           for s in chain.stages if s.scope == "clip" or s.clip_keys}
    RigTransform(rig_params, {action: own}, chain.entries).save(tmp_path / "preproc.npz")
    loaded = RigTransform.load(tmp_path / "preproc.npz")
    inverse, stored = loaded.prepare_chain(), loaded.params_for(action)
    dropped = [n for n in rest.names if n not in prepared.names]
    _assert_same_world(inverse.invert(prepared, stored), planted, EXACT_TOL, f"{rig}: a supplied clip restored", dropped)

    # A generated clip has no record: it stands where the rig's clips stand, on the rig's own bind.
    generated = {s.name: {k: v for k, v in stored[s.name].items() if k not in s.clip_keys} for s in inverse.stages}
    back = inverse.invert(prepared, generated)
    at = back.names.index(name)
    np.testing.assert_allclose(back.translations[:, at], np.tile(rest.offsets[j] + shift, (back.n_frames, 1)), rtol=0, atol=tolerance)
    np.testing.assert_allclose(back.offsets[at], rest.offsets[j], rtol=0, atol=tolerance)

    # The stage goes by name: the same joints in another order, deepest last and siblings reversed.
    k = [s.name for s in chain.stages].index("enforce_rigid")
    stage, fitted = chain.stages[k], rig_params["enforce_rigid"]
    before, _ = replace(chain, stages=chain.stages[:k]).apply(planted, resolved, rig_params)
    order = sorted(range(before.n_joints), key=lambda i: (len(_chain(before.parents, i)), -i))
    parents = [order.index(int(before.parents[i])) if before.parents[i] >= 0 else -1 for i in order]
    shuffled = replace(
        before, rotations=before.rotations[:, order], translations=before.translations[:, order],
        offsets=before.offsets[order], parents=np.array(parents, dtype=np.int32), names=tuple(before.names[i] for i in order))
    assert shuffled.names != before.names, f"{rig}: the joints kept their order"
    rigid = stage.apply(shuffled, fitted)
    _assert_same_world(rigid, stage.apply(before, fitted), EXACT_TOL, f"{rig}: fitted offsets by name")
    _assert_same_world(stage.invert(rigid, {**fitted, **stage.record(shuffled, fitted)}), before, EXACT_TOL,
                       f"{rig}: dropped translation by name")

    with pytest.raises(ValueError, match="two frames"):
        chain.fit_rig(rest, resolved, evidence=RigEvidence(tuple(poses), skin))
    with pytest.raises(ValueError, match="fit"):
        chain_with(joint_translation="fitt")


def test_round_trip_mesh(clip: Path, tmp_path, request):
    """The mesh-format ends of the loop, against the source file itself, in the
    format of the rig's rest asset (`RigRecord.asset`): FBX (Truebones, UniMate)
    or GLB (Objaverse).

    1. The writer (`FBX.from_animation` or `GLB.from_animation`) puts the
       restored clip on the rest asset, the vendor's file held in the rest pose, by node
       name, and the file read back holds the source's own world transform
       wherever the round trip promises one (`test_round_trip`'s export leg):
       the root's position, and the orientation of every joint the round trip
       keeps, leaves included (a BVH cannot show a leaf's rotation; a node
       and the mesh skinned to it do). In a GLB, the position and the orientation
       of each removed joint with no kept joint above it too, where the clip's
       record replays it (`RigRecord.held`). Node scale: FBX holds the asset's world
       scale; GLB the asset's local scale, so the world scale is the source's.
    2. The prepared clip and the model view, written onto the same asset in
       canonical space (`RigRecord.placement`), read back with every joint where
       the prepared clip (for the model view: its expansion) has it.
    """
    dataset = request.config.getoption("--dataset")
    data = _config(dataset).data
    if data.source.type != "fbx_cache":
        pytest.skip(f"{dataset}'s source is not FBX or GLB: there is no source file to write back onto")
    corpus = Path("data") / dataset
    rig, action = clip.parent.name, clip.stem
    record = _record(corpus, rig)
    prepared = RigidBodyAnimation.load(clip).as_rigid_body(joint_translation="drop")
    model = apply_reduction(prepared, record.reduction)
    kind = record.asset.suffix.lower()
    if kind == ".glb":
        from poseydon.io.gltf import GLB as writer

        def read(path):   # a GLB has no frame rate: its keys are seconds, read at the clip's
            return writer.read(path, animation=tuple(range(len(writer.read(path, None).animations))), fps=prepared.fps)
    else:
        writer = pytest.importorskip(
            "poseydon.io.fbx", reason="needs the FBX SDK (uv sync --group fbx)", exc_type=ImportError
        ).FBX
        read = writer.read

    restored = record.restore(model, facing_from=action)
    stays = record.held(restored.n_frames, action) if kind == ".glb" else record.fixed
    writer.from_animation(restored, record.asset, fixed=stays).write(tmp_path / f"out{kind}")
    back = read(tmp_path / f"out{kind}")
    asset = read(record.asset)
    assert back.fps == pytest.approx(prepared.fps), "original file: frame rate differs"
    assert back.names == asset.names, "original file: node hierarchy differs from the asset"
    np.testing.assert_array_equal(back.parents, asset.parents)

    # The source file's world transforms over the frames the prepared clip kept.
    start, stop, step = (int(x) for x in record.clip_params[action]["frames"]["window"])
    with np.load(Path(data.source.cache) / rig / f"{action}.npz") as cached:
        source_names = [str(n) for n in cached["names"]]
        source_world = cached["world"][start:stop:step]
    world = back.world()
    assert len(world) == len(source_world), "original file: frame count differs"
    # What the round trip keeps: not the joints rig cleanup removed (but see `tops`), nor the
    # chain above a promoted root (its recorded names end with the root itself)
    # and its dead branches.
    prune = record.params.get("prune_unskinned", {})
    promote = record.params.get("promote_root", {})
    dropped = {str(n) for n in prune.get("removed", ())} | {str(n) for n in promote.get("names", ())[:-1]}
    dropped |= {str(n) for n in promote.get("dead_names", ())}
    # ...nor what the reduction removed: a dropped joint, or the joint a fold
    # went into, which loses its own rotation (as in `test_round_trip`).
    ops = record.reduction.ops
    dropped |= {op.name for op in ops if op.kind == DROP} | {op.parent for op in ops if op.kind == COLLAPSE}
    # A GLB of a replayed clip holds the source's motion on each removed joint with no kept joint above it.
    tops: list[str] = []
    if stays != record.fixed:
        pruned = {restored.names.index(str(n)) for n in prune["removed"]}
        tops = [restored.names[j] for j in sorted(pruned - _pruned_tolerance(restored, pruned).keys())]
        dropped -= set(tops)
    # Leaves included: a node holds its own rotation, and the mesh shows it.
    root = prepared.names[0]
    checked = [n for n in restored.names if n not in dropped]
    got = np.stack([world[:, back.names.index(n)] for n in checked], axis=1)
    want = np.stack([source_world[:, source_names.index(n)] for n in checked], axis=1)
    # Without `tops`: a removed root can stand far from the body, and would loosen every tolerance.
    extent = _extent(want[:, [k for k, n in enumerate(checked) if n not in tops]][..., :3, 3])
    placed = [root, *tops]
    miss = world[:, [back.names.index(n) for n in placed]] - source_world[:, [source_names.index(n) for n in placed]]
    err = np.linalg.norm(miss[..., :3, 3], axis=-1).max(axis=0) / extent
    worst = int(err.argmax())
    assert err[worst] <= FBX_TOL, f"original file: `{placed[worst]}` off the source file by {err[worst]:.2e} of extent"
    # Orientation only: world scale is the asset's (an `Animation` has none; Anaconda's clips disagree by 0.4%).
    # A mirrored frame drops its x axis (`unmirrored`, the reader's convention) frame by frame: a clip can
    # animate a node's scale through zero, mirroring it where the asset is not.
    err = np.abs(rotation_part(unmirrored(got[..., :3, :3])) - rotation_part(unmirrored(want[..., :3, :3]))).max(axis=(0, 2, 3))
    worst = int(err.argmax())
    assert err[worst] <= FBX_TOL, f"original file: `{checked[worst]}` turned off the source file by {err[worst]:.2e}"
    # Scale. FBX: the asset's world scale (Bear's `feast` animates a neck's scale by 3.5%, which an `Animation`
    # cannot carry). GLB: the asset's local scale, as glTF's clips keep it, so world scale and shear under an uneven
    # parent match the source wherever it keeps that local scale (a clip animating scale is Bear's same loss).
    if kind == ".glb":
        source_all = source_world[:, [source_names.index(n) for n in asset.names]]
        source_local = np.linalg.inv(source_all[:, np.maximum(asset.parents, 0)]) @ source_all
        source_local[:, asset.parents < 0] = source_all[:, asset.parents < 0]
        first = asset.world()[:1]
        asset_local = np.linalg.inv(first[:, np.maximum(asset.parents, 0)]) @ first
        asset_local[:, asset.parents < 0] = first[:, asset.parents < 0]
        local_scale = np.linalg.norm(source_local[..., :3, :3], axis=-2) / np.linalg.norm(asset_local[..., :3, :3], axis=-2)
        # Kept: the source holds the asset's local scale (1e-5: per node, so a chain stays under 1e-4), and
        # an undriven node (held at the asset's local) its local transform too: the source moving a node
        # above the skeleton turns an uneven parent scale under the joints, which changes their shear.
        kept = np.abs(local_scale - 1).max(axis=(0, 2)) <= 1e-5
        undriven = np.array([n not in restored.names or n in stays for n in asset.names])
        kept &= ~undriven | (np.abs(source_local[..., :3, :3] - asset_local[..., :3, :3]).max(axis=(0, 2, 3)) <= 1e-5)
        # a node's world scale holds only if every node above it is kept too
        held = [n for n in checked if all(kept[a] for a in _chain(asset.parents, asset.names.index(n)))]
        rest = source_world[:, [source_names.index(n) for n in held]]
        got = got[:, [checked.index(n) for n in held]]
        what = "the source's"
    else:
        rest = asset.world()[:1, [asset.names.index(n) for n in checked]]
        what = "the asset's"
    spread = np.abs(np.linalg.norm(got[..., :3, :3], axis=-2) / np.linalg.norm(rest[..., :3, :3], axis=-2) - 1).max(initial=0.0)
    assert spread <= 1e-4, f"original file: a node's scale is {spread:.1%} off {what}"
    if kind == ".glb":   # the verifier's loss laws (`local_scale`, a GLB's) keep a clip held at rest where it is
        loss = loss_record(SimpleNamespace(data_name=dataset, rig=rig, action=action, skin_fbx=None))
        order = sorted(range(len(back.names)), key=lambda j: len(_chain(back.parents, j)))   # parents first
        if dataset not in _sources:
            _sources[dataset] = SOURCES.build(data.source)
        # the rig's rest pose: its rest clip's bind (`FbxCache.rest`), which another clip's need not equal
        with np.load(Path(data.source.cache) / rig / f"{_sources[dataset].rest_clip(rig)}.npz") as cached:
            rest_names = [str(n) for n in cached["names"]]
            bind = np.where(np.isnan(cached["bind"]), cached["world"][0], cached["bind"])
        bind = bind[[rest_names.index(back.names[j]) for j in order]]
        # each node in its own unit: a mesh node at scale 1 widens no limit of a joint in centimetres
        frame_scale = np.abs(bind[:, :3, :3]).max(axis=(1, 2))
        frame_scale[frame_scale == 0] = 1.0
        parents = np.array([order.index(p) if p >= 0 else -1 for p in back.parents[order]])
        outside = tuple(back.names[j] for j in order if back.names[j] not in restored.names)   # the writer holds them
        still = laws.SourcePose(tuple(back.names[j] for j in order), parents, bind[None], bind, local_scale=True,
                                held=outside)
        stages = [s for s in loss.stages if s not in loss.reduction]   # a reduction rule's recorded turn is no rest
        held = laws.expected_pose(still, stages, loss.params | {"enforce_rigid": {}}).world[0]
        moved = np.linalg.norm(held[:, :3, 3] - bind[:, :3, 3], axis=-1) / extent
        turned = np.abs(held[:, :3, :3] - bind[:, :3, :3]).max(axis=(1, 2)) / frame_scale
        # `np.maximum` keeps a NaN, which Python's `max` drops
        off = np.maximum(moved, turned)
        worst = int(off.argmax())
        assert off[worst] <= EXACT_TOL, \
            f"loss laws {stages}: at rest, `{still.names[worst]}` moves {moved[worst]:.2e} of extent, turns {turned[worst]:.2e}"
        # ...and put the moving clip where the file has it, removed joints and node scale included
        clip_pose = replace(still, world=source_world[:, [source_names.index(n) for n in still.names]],
                            asset=asset.world()[0][order])
        want = laws.expected_pose(clip_pose, loss.stages, loss.params).world
        got = back.world()[:, order]
        moved = np.linalg.norm(got[..., :3, 3] - want[..., :3, 3], axis=-1).max(axis=0) / extent
        turned = np.abs(got[..., :3, :3] - want[..., :3, :3]).max(axis=(0, 2, 3)) / frame_scale
        off = np.maximum(moved, turned)
        worst = int(off.argmax())
        assert off[worst] <= FBX_TOL, \
            f"loss laws: `{still.names[worst]}` off the file by {moved[worst]:.2e} of extent, its frame by {turned[worst]:.2e}"

    # 2. Prepared and model files: the same asset, mesh and all, placed in
    #    canonical space with every joint where the prepared clip has it.
    for name, target in (("prepared", prepared), ("model", model)):
        placed, space = record.placement(target, facing_from=action)
        # The model view against its own expansion: the reduction's still joints
        # are approximate (FireAnt's `ProjectileNode_Fire`: 2.6e-4 of extent).
        expected = prepared if target is prepared else record.expand(model)
        writer.from_animation(placed, record.asset, space, record.fixed).write(tmp_path / f"{name}{kind}")
        back = read(tmp_path / f"{name}{kind}")
        assert back.names == asset.names, f"{name} file: node hierarchy differs from the asset"
        assert back.fps == pytest.approx(prepared.fps), f"{name} file: frame rate differs"
        joints = [n for n in expected.names if n in back.names]
        got = back.world()[:, [back.names.index(n) for n in joints]][..., :3, 3]
        want = expected.global_positions()[:, [expected.names.index(n) for n in joints]]
        err = np.linalg.norm(got - want, axis=-1).max() / np.ptp(want[0], axis=0).max()
        assert err <= FBX_TOL, f"{name} file: joints off by {err:.2e} of extent"
