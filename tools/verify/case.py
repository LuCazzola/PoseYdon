"""One verifier case: the stage files of a built round trip, and the frames to judge."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.verify.scene import Take, is_glb

NO_REST = "the rig's preproc.npz records no rest skeleton: prepare the corpus again"


@dataclass
class Case:
    """``files`` are the files under test by name; ``clip_fbx`` is the clip's own vendor
    file (joint motion) and ``skin_fbx`` the rig's reference (mesh, skin, bind). Both are the vendor's
    files, FBX or GLB; ``clip_animation`` and ``skin_animation`` say which animations of a GLB to read
    (`clip_take`, `skin_take`). Frames are positions in the file under test and in ``clip_fbx``."""

    data_name: str
    rig: str
    action: str
    files: dict[str, Path]
    clip_fbx: Path
    skin_fbx: Path
    frames: np.ndarray
    source_frames: np.ndarray
    # the clip's recorded (start, stop, step) over the vendor keys
    window: tuple[int, int, int] | None = None
    # the file is the source clip written with no preparation (`build --floor`)
    floor: bool = False
    # the run directory, where `blender_read.py` leaves its output and the sheets go
    run: Path | None = None
    # written by C2a, C2b and C4
    sheets: list[Path] = field(default_factory=list)
    # `judge(sheets=False)` turns them off
    draw_sheets: bool = True
    clip_animation: tuple[int, ...] | None = None
    skin_animation: tuple[int, ...] | None = None

    @property
    def clip_take(self) -> Take:
        return Take(self.clip_fbx, self.clip_animation)

    @property
    def skin_take(self) -> Take:
        return Take(self.skin_fbx, self.skin_animation)


@dataclass
class LossRecord:
    """What the pipeline recorded about a rig: the lossy stages a clip went through, in order, with
    the parameters their laws need, the asset the returned file is written onto and where the dataset's
    rest pose comes from (`rest_asset: true` in its source config: the asset; else the vendor file's bind)."""

    stages: list[str]
    params: dict[str, dict]
    # the FBX or GLB the returned file is written onto
    asset: Path
    # the file whose bind is the dataset's rest pose; None where the asset's pose is it
    bind_of: Path | None
    # the stages that are the reduction's rules: the model view, not the prepared clip
    reduction: tuple[str, ...] = ()
    # the source rig's joints; a GLB's other nodes stay as the asset has them
    joints: tuple[str, ...] = ()
    # the vendor's rest-pose BVH that the asset's bones come from; None where they come from a bind
    rest_pose: Path | None = None


def _rest_pose_file(data, manifest, rig: str) -> Path | None:
    return None if manifest.rest_pose is None else Path(data.paths.raw) / "source" / rig / manifest.rest_pose


def loss_record(case: Case) -> LossRecord:
    """Read the rig's preparation and reduction records (the only place the verifier reads them)."""
    from poseydon.config import load_data  # noqa: PLC0415 - the SDK-free tools stay importable without it
    from poseydon.core.skeleton import SkeletonManifest  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.export import RigRecord  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.features.reduce import load_still  # noqa: PLC0415 - the pipeline loads only when this runs

    data = load_data(case.data_name)
    root = Path(data.paths.root)
    record = RigRecord.load(root, case.rig, rigs_dir=Path(data.paths.rigs))
    stages = [s.name for s in record.chain.stages]
    params: dict[str, dict] = {s: {} for s in stages}
    promote = record.params.get("promote_root", {})
    if "promote_root" in params:
        params["promote_root"] = {"chain": [str(n) for n in promote["names"][:-1]],
                                  "dead": [str(n) for n in promote["dead_names"]]}
    # `4_roundtrip` is restored with the clip's own record, where it has one
    own = record.clip_params.get(case.action, {})
    if "enforce_rigid" in params:
        params["enforce_rigid"] = {"replayed": "dropped" in own.get("enforce_rigid", {})}
    prune = record.params.get("prune_unskinned")
    if prune is not None:
        params["prune_unskinned"] = {"removed": [str(n) for n in prune["removed"]],
                                     "kind": [str(k) for k in prune["kind"]],
                                     "source_names": [str(n) for n in prune["source_names"]],
                                     "replayed": "translations" in own.get("prune_unskinned", {}),
                                     "roots_held": record.asset.suffix.lower() != ".glb"}
    with np.load(record.rigs_dir / case.rig / "skeleton.npz", allow_pickle=True) as z:
        still = load_still(z)
    # The rules the rig recorded are its stages: one with no law reaches MissingLaw even if it removed nothing.
    for rule in record.reduction_rules:
        stages.append(rule.name)
        params[rule.name] = {"names": [], "parents": [], "rotations": []}
    for op in record.reduction.ops:
        rule = "fold_into_root" if op.kind == "collapse" else "drop_still" if op.name in still else "drop_end_sites"
        if rule in params:
            params[rule]["names"].append(op.name)
            params[rule]["parents"].append(op.parent)
            params[rule]["rotations"].append(list(op.rotation))
    if "fold_into_root" in params:
        params["fold_into_root"]["relative"] = "rest_relative" in stages
    # up_axis, then face_rest_axis, conjugated every recorded local rotation
    if "drop_still" in params:
        turn = Rotation.identity()
        for stage in ("up_axis", "face_rest_axis"):
            if stage in record.params:
                turn = Rotation.from_quat(np.asarray(record.params[stage]["rotation"])) * turn
        params["drop_still"]["turn"] = turn.as_matrix().tolist()
    rest_asset = getattr(data.source, "rest_asset", False)
    manifest = SkeletonManifest.load(Path(data.paths.rigs) / case.rig / "manifest.yaml")
    return LossRecord(stages, params, record.asset, None if rest_asset else case.skin_fbx,
                      tuple(rule.name for rule in record.reduction_rules),
                      tuple(str(n) for n in record.rest["names"]) if record.rest else (),
                      _rest_pose_file(data, manifest, case.rig) if rest_asset else None)


def recorded_space(case: Case, stage: str) -> np.ndarray:
    """The 4x4 similarity `RigRecord.placement` puts a stage file's scene in (``2_prepared`` or ``3_model``)."""
    from poseydon.config import load_data  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.core.animation import RigidBodyAnimation  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.export import RigRecord  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.features.reduce import apply_reduction  # noqa: PLC0415 - the pipeline loads only when this runs

    data = load_data(case.data_name)
    root = Path(data.paths.root)
    record = RigRecord.load(root, case.rig, rigs_dir=Path(data.paths.rigs))
    prepared = RigidBodyAnimation.load(root / "clips" / case.rig / f"{case.action}.npz").as_rigid_body(joint_translation="drop")
    anim = prepared if stage == "2_prepared" else apply_reduction(prepared, record.reduction)
    return record.placement(anim, facing_from=case.action)[1]


@dataclass
class ZeroRecord:
    """What the pipeline declares about a rig's zero: the preparation stages, the rig's `rest.npz`, the
    prepared joints, and the manifest's definition of the rest pose's frame (``ground`` is the mode of
    the rig's `ground` stage, None where the chain has none)."""

    stages: tuple[str, ...]
    rest: Path
    joints: tuple[str, ...]
    # (right, left) pairs
    facing: tuple[tuple[str, str], ...]
    extra_yaw_deg: float
    up_axis: str
    ground: str | None
    # joints a file holds by structure (`RigRecord.fixed`)
    fixed: tuple[str, ...]
    # the 4x4 similarity `RigRecord.placement` puts the zero in
    space: np.ndarray
    # the manifest's rest-pose BVH, None when the rig's rest is its bind
    rest_pose: Path | None


def zero_clip(record):
    """The zero pose: identity rotations on the rig's `skeleton.npz` offsets, the root where its rest-pose clip
    (`rest_action`) stands at frame 0."""
    from poseydon.core.animation import RigidBodyAnimation  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.core.rotations import QUAT_IDENTITY  # noqa: PLC0415 - the pipeline loads only when this runs

    with np.load(record.rigs_dir / record.rig / "skeleton.npz", allow_pickle=True) as z:
        offsets, parents, names = z["offsets"], z["parents"].astype(np.int32), tuple(str(n) for n in z["names"])
        clip = record.corpus / "clips" / record.rig / f"{z['rest_action']}.npz"
    if not clip.is_file():
        raise FileNotFoundError(f"{record.rig}: the rest clip {clip} is missing, so the zero has no root")
    return RigidBodyAnimation.from_root_motion(
        rotations=np.tile(QUAT_IDENTITY, (1, len(names), 1)), root_pos=RigidBodyAnimation.load(clip).root_pos[:1].copy(),
        offsets=offsets, parents=parents, names=names, fps=30.0)


def zero_record(case: Case) -> ZeroRecord:
    from poseydon.build.sources import REST_CACHE, rig_cache  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.config import load_data  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.core.skeleton import SkeletonManifest  # noqa: PLC0415 - the pipeline loads only when this runs
    from poseydon.export import RigRecord  # noqa: PLC0415 - the pipeline loads only when this runs

    data = load_data(case.data_name)
    root = Path(data.paths.root)
    rigs = Path(data.paths.rigs)
    manifest = SkeletonManifest.load(rigs / case.rig / "manifest.yaml")
    stage = next((s for s in data.prepare if s.type == "ground"), None)
    with np.load(rigs / case.rig / "skeleton.npz", allow_pickle=True) as z:
        joints = tuple(str(n) for n in z["names"])
    record = RigRecord.load(root, case.rig, rigs_dir=rigs)
    return ZeroRecord(tuple(s.name for s in record.chain.stages),
                      rig_cache(root, case.rig) / REST_CACHE, joints,
                      tuple((p.right, p.left) for p in manifest.facing), manifest.extra_yaw_deg, manifest.up_axis,
                      None if stage is None else str(manifest.ground or stage.mode), record.fixed,
                      record.placement(zero_clip(record))[1], _rest_pose_file(data, manifest, case.rig))


def rig_skin(data, rig: str) -> Path:
    """The vendor file the rig's rest asset was built from: its reference skin."""
    from poseydon.build.sources import REST_CACHE, rig_cache  # noqa: PLC0415 - the pipeline loads only when this runs

    rest = rig_cache(data.paths.root, rig) / REST_CACHE
    with np.load(rest) as z:
        if "source_fbx" not in z.files:
            raise LookupError(f"{rest} records no source_fbx: rebuild it with tools/build_rest_fbx.py")
        return Path(str(z["source_fbx"]))


def index_takes(data, rig: str) -> dict[str, Take]:
    """The rig's vendor clips, as the dataset's clip index lists them: action -> its file, and which of a GLB's
    animations make it."""
    from poseydon.build.sources import fbx_index, index_animations  # noqa: PLC0415 - the pipeline loads only when this runs

    animations, source = index_animations(data.source.index), Path(data.paths.raw) / "source"
    return {action: Take(source / file, animations.get((rig, action), (0,)) if is_glb(file) else None)
            for r, action, file in fbx_index(data.source.index) if r == rig}


def rig_take(data, rig: str) -> Take:
    """`rig_skin`, read with the animations of the rig's rest clip: a GLB's bind has the size its clip plays at."""
    from poseydon.build.sources import SOURCES, index_animations  # noqa: PLC0415 - the pipeline loads only when this runs

    path = rig_skin(data, rig)
    if not is_glb(path):
        return Take(path)
    rest = SOURCES.build(data.source).rest_clip(rig)
    return Take(path, index_animations(data.source.index).get((rig, rest), (0,)))


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit(root: str | Path = ".") -> str:
    """HEAD of the checkout, read from `.git` (needs no git binary)."""
    git = Path(root) / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()
        packed = (git / "packed-refs").read_text().splitlines()
        return next(line.split()[0] for line in packed if line.endswith(" " + ref))
    except (OSError, StopIteration):
        return "unknown"


def sample_frames(world: np.ndarray, n: int) -> np.ndarray:
    """``n`` evenly spaced frames plus the frame of largest joint speed, sorted, unique.
    ``world`` is ``(F, N, 4, 4)``."""
    count = len(world)
    picked = set(np.linspace(0, count - 1, min(n, count)).round().astype(int))
    if count > 1:
        speed = np.linalg.norm(np.diff(world[..., :3, 3], axis=0), axis=-1).max(axis=1)
        picked.add(int(speed.argmax()) + 1)
    return np.array(sorted(picked), dtype=int)


def load_case(run_dir: str | Path) -> Case:
    meta = json.loads((Path(run_dir) / "case.json").read_text())
    return Case(meta["data"], meta["rig"], meta["action"],
                {k: Path(v) for k, v in meta["files"].items()}, Path(meta["clip_fbx"]), Path(meta["skin_fbx"]),
                np.array(meta["frames"], dtype=int), np.array(meta["source_frames"], dtype=int),
                tuple(meta["window"]) if meta.get("window") else None, bool(meta.get("floor", False)), Path(run_dir),
                clip_animation=_animation(meta.get("clip_animation")), skin_animation=_animation(meta.get("skin_animation")))


def _animation(saved: list[int] | None) -> tuple[int, ...] | None:
    return None if saved is None else tuple(saved)
