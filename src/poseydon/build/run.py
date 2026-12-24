"""Building a corpus from a data config: stage 1 (raw clips to prepared, invertible ones) and stage 2
(`poseydon.build.pipeline`: features, per-rig statistics and the clip index), as `poseydon prepare` runs them.

For every rig with a manifest under the dataset's ``paths.rigs``, stage 1 reads every raw clip its ``source:``
lists, runs it through the dataset's ``prepare:`` chain (`poseydon.build.prepare.chain_from`) and writes the result
to ``paths.root/clips/<Rig>/<action>.bvh``. The fitted transform, and the chain itself, go to
``paths.rigs/<Rig>/preproc.npz`` so the corpus can be turned back into what it came from. `prepare` first writes the
manifests it is given in code to ``paths.rigs``, and writes the splits given in code into the clips' label files
between the two stages.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import re
import shutil
import warnings as warnings_module
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from poseydon.build.clips import CLIP_OPS, MaxLength, apply_clip_ops
from poseydon.build.corpus import read_labels, rest_action, write_labels
from poseydon.build.index import SEPARATOR
from poseydon.build.pipeline import BuildConfig, BuildResult, build_all
from poseydon.build.prepare import (
    CLIP,
    BoneRelative,
    EnforceRigid,
    PrepareChain,
    PutOnGround,
    RigEvidence,
    RigTransform,
    chain_from,
    tree_diameter,
)
from poseydon.build.report import PreparationReport
from poseydon.build.sources import SOURCES
from poseydon.core.rotations import QUAT_IDENTITY, euler_to_quat, quat_apply, quat_inverse
from poseydon.core.skeleton import ManifestError, SkeletonManifest, resolve
from poseydon.ingest.pipeline import available_rigs
from poseydon.io.bvh import BVH

_TARGET_FORWARD = np.array([0.0, 0.0, 1.0])


class NoCharacterError(FileNotFoundError):
    """A preparation found no character."""


@dataclass
class PrepareResult:
    """What stage 1 wrote over a corpus."""

    clips: int = 0
    frames: int = 0
    rigs: list[str] = field(default_factory=list)
    #: ``Rig-action`` (or a whole ``Rig``) -> the reason a ``clips:`` op dropped it.
    dropped: dict[str, str] = field(default_factory=dict)
    #: Each rig's prepared rest skeleton: its joint names and tree diameter.
    prepared: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def chain_for(prepare, source_channels: tuple[tuple[str, ...], ...] | None,
              root: str | Path | None = None) -> PrepareChain:
    """The dataset's chain, with THIS rig's real channel layout given to
    `EnforceRigid`, whose `fit` records it verbatim rather than inferring a
    layout from the (often single-frame, under-declaring) rest pose. It gives
    the corpus root to `PutOnGround`, which finds the rest mesh under it."""
    chain = chain_from(prepare)
    stages = tuple(
        dataclasses.replace(stage, source_channels=source_channels) if isinstance(stage, EnforceRigid)
        else dataclasses.replace(stage, mesh_root=root) if isinstance(stage, PutOnGround) and root is not None
        else stage
        for stage in chain.stages
    )
    return PrepareChain(stages, chain.entries)


def prepare_rig(
    manifest: SkeletonManifest, data, dropped: dict[str, str] | None = None,
    prepared: dict[str, dict] | None = None,
) -> tuple[int, list[str], int]:
    """Prepare every raw clip for one rig. Returns (n_written, warnings, n_frames).

    The dataset's ``clips:`` ops (`poseydon.build.clips`) trim and filter around
    ``prepare:``. A clip they drop is written nowhere; it lands, with its reason,
    in the rig's ``report.json`` and in ``dropped`` (``Rig-action`` -> reason).
    ``prepared``, if given, receives the rig's prepared rest skeleton (joint names
    and tree diameter).
    """
    warnings: list[str] = []
    dropped = {} if dropped is None else dropped
    ops = CLIP_OPS.build_all(data.clips)
    windowed = any(isinstance(op, MaxLength) and op.mode == "windows" for op in ops)
    out_root = Path(data.paths.root)
    rig_dir = Path(data.paths.rigs) / manifest.name
    source = SOURCES.build(data.source)
    try:
        rest = source.rest(data, manifest)
        rest_channels = source.rest_channels(data, manifest)
        actions = source.actions(data, manifest)
    except ValueError as error:
        return 0, [f"{manifest.name}: {error}"], 0

    chain = chain_for(data.prepare, rest_channels, out_root)
    # A stage that decides from the whole rig (`prune_unskinned`) reads every clip
    # and the skin; those clips are then written from the same load.
    loaded: dict[str, object] = {}
    evidence = RigEvidence()
    report = PreparationReport.start(out_root.name, manifest.name, manifest.authority)
    try:
        if any(stage.uses_evidence for stage in chain.stages):
            loaded = {c.action: c for c in source.clips(data, manifest)}
            evidence = RigEvidence(tuple(c.anim for c in loaded.values()), source.skin(data, manifest))
        # e.g. `ground: mesh` falling back
        with warnings_module.catch_warnings(record=True) as caught:
            warnings_module.simplefilter("always")
            rig_params = chain.fit_rig(rest, resolve(manifest, rest.names), audit=report, evidence=evidence)
    except (ValueError, ManifestError) as error:
        # e.g. a facing joint the rig cleanup removed
        return 0, [f"{manifest.name}: {error}"], 0
    warnings.extend(str(w.message) for w in caught)
    # empty for `bvh_files`: `--data truebones` writes what it always did
    dropped.update(source.dropped)
    report.dropped.update(source.dropped)

    # A rig-level op judges the skeleton as the clips will have it; a rest pose
    # that is none of the source's clips (a bind pose, a one-frame T-pose) is
    # prepared to be written as one.
    rest_name = rest_action(manifest)
    own_rest = rest_name not in actions
    if ops or own_rest:
        try:
            prepared_rest, rest_params = chain.apply(rest, resolve(manifest, rest.names), rig_params)
        except Exception as error:  # noqa: BLE001 - one rig must not abort the corpus
            return 0, [f"{manifest.name}: {type(error).__name__}: {error}"], 0
        if prepared is not None:
            prepared[manifest.name] = {"joints": list(prepared_rest.names),
                                       "diameter": tree_diameter(prepared_rest.offsets, prepared_rest.parents)}
        for op in ops:
            if reason := op.rig(prepared_rest, manifest.name):
                dropped[manifest.name] = report.dropped[manifest.name] = reason
                # an earlier run's
                shutil.rmtree(out_root / "clips" / manifest.name, ignore_errors=True)
                (rig_dir / "preproc.npz").unlink(missing_ok=True)
                report.write(rig_dir / "report.json")
                return 0, [f"{manifest.name}: skipped, {reason}"], 0

    # A plain BVH loses a leaf joint's rotation, so the files keep it (`BVH.from_animation`, `leaf_rotations`):
    # an FBX has no End Sites, so its wing, toe and ear tips and the joints `prune_unskinned` leaves childless are
    # leaves. A BVH source's leaves are End Sites, which come back as they were.
    clips_dir = out_root / "clips" / manifest.name
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_params: dict[str, dict] = {}
    # written as the one-frame clip `rest_action` names
    if own_rest:
        BVH.from_animation(prepared_rest, leaf_rotations=True).write(clips_dir / f"{rest_name}.bvh")
        # stage 2 reads its facing like any clip's
        clip_params[rest_name] = {
            stage.name: rest_params[stage.name] for stage in chain.stages if stage.scope == CLIP
        } | {"frames": {"window": np.array((0, 1, 1))}}

    # clips a `clips:` op cut, whose lowest joint is no longer the grounded one
    cropped: set[str] = set()
    n_written = n_frames = 0
    for action in actions:
        # One bad clip must not cost a whole species: some Truebones clips are rigged unlike their own T-pose
        # (Elephant's __Take_001 has 43 joints against the T-pose's 51), so they are reported and skipped.
        clip_id = f"{manifest.name}-{action}"
        kept, reason = [], None
        try:
            clip = loaded.get(action) or source.clip(data, manifest, action)
            resolved = resolve(manifest, clip.anim.names)
            # Head trim and fps halving first, so `face_axis` fits on the trimmed
            # clip's frame 0; the other ops judge the prepared clip.
            trimmed = apply_clip_ops(ops, clip.anim, clip_id, "source")
            if isinstance(trimmed, str):
                reason = trimmed
            else:
                for sub, window in trimmed:
                    prepared_clip, params = chain.apply(sub, resolved, rig_params, audit=report)
                    result = apply_clip_ops(ops, prepared_clip, clip_id, "prepared", base=window)
                    if isinstance(result, str):
                        reason = result
                    else:
                        kept += [(piece, w, params, window) for piece, w in result]
        except Exception as error:  # noqa: BLE001 - collect, don't abort the corpus
            warnings.append(
                f"{manifest.name}/{action}: {type(error).__name__}: {error}"
            )
            continue
        if not kept:
            dropped[clip_id] = report.dropped[clip_id] = reason
            continue
        for i, (piece, window, params, base) in enumerate(kept):
            name = f"{action}_w{i:03d}" if windowed else action
            BVH.from_animation(piece, leaf_rotations=True).write(clips_dir / f"{name}.bvh")
            clip_params[name] = {
                stage.name: params[stage.name] for stage in chain.stages
                if stage.scope == CLIP
            }
            # Source-frame `range(start, stop, step)` this clip came from.
            clip_params[name]["frames"] = {"window": np.array(window)}
            # A rig-scoped stage's per-clip record covers the frames `chain.apply`
            # saw (`base`); a later clip op may have kept only some of them.
            rows = (np.arange(*window) - base[0]) // base[2]
            for stage in chain.stages:
                if stage.scope != CLIP and stage.clip_keys:
                    clip_params[name][stage.name] = {key: params[stage.name][key][rows] for key in stage.clip_keys}
            if tuple(window) != (0, clip.anim.n_frames, 1):
                cropped.add(name)
            n_written += 1
            n_frames += piece.n_frames

    # What an earlier run wrote and this one did not (a clip now dropped or skipped,
    # `_wNNN` windows of another `max_length` mode, an action no longer listed) goes,
    # stage 2's files of the same clip with it: stage 2 reads every BVH here.
    for path in clips_dir.iterdir():
        if path.suffix in (".bvh", ".npz", ".yaml") and path.stem not in clip_params:
            path.unlink()

    report.write(rig_dir / "report.json")
    source_rest = {"names": np.array(rest.names), "parents": np.asarray(rest.parents), "offsets": rest.offsets}
    RigTransform(rig_params=rig_params, clip_params=clip_params, chain=chain.entries, rest=source_rest).save(
        rig_dir / "preproc.npz"
    )
    warnings.extend(_sanity_check(manifest, clips_dir, rig_params.get("bone_relative"), chain, cropped))
    return n_written, warnings, n_frames


def _characters(folder: Path, rigs: list[str] | None, given: Iterable[str] = ()) -> list[str]:
    """The characters of ``folder``, limited to ``rigs``; ``given`` are names whose manifest is about to be written."""
    found = available_rigs(folder)
    names = found if rigs is None else [name for name in found if name in rigs]
    if names or list(given):
        return names
    if rigs is None:
        raise NoCharacterError(f"no character in {folder}: each character is a folder there with its "
                               "`manifest.yaml`, or a manifest given to `poseydon.api.prepare`")
    if not rigs:
        raise NoCharacterError(f"`rigs` names no character (of {len(found)} in {folder})")
    raise NoCharacterError(f"none of the rigs {list(rigs)} is in {folder}, which holds {len(found)} characters")


def _new_manifests(manifests, folder: Path) -> dict[str, str | None]:
    """Each given character's new ``manifest.yaml`` text, or None when its file says the same. Writes nothing."""
    if isinstance(manifests, (str, Path, Mapping, SkeletonManifest)):
        raise TypeError(f"`manifests` takes a list, one manifest per character, not a `{type(manifests).__name__}`")
    new: dict[str, str | None] = {}
    for item in manifests:
        # No `defaults`: the dataset's contact thresholds are not the character's.
        manifest = SkeletonManifest.load(item)
        name = manifest.name
        if name in (".", "..") or Path(name).name != name:
            raise ManifestError(f"manifest of `{name}`: `skeleton` must be one folder name")
        if name in new:
            raise ManifestError(f"two manifests name the character `{name}`")
        text = yaml.safe_dump(manifest.to_mapping(), sort_keys=False)
        path = folder / name / "manifest.yaml"
        if path.is_file():
            there = SkeletonManifest.load(path)
            differs = [f"  {key.name}: {getattr(there, key.name)!r} in the file, {getattr(manifest, key.name)!r} given"
                       for key in dataclasses.fields(manifest)
                       if key.name != "source" and getattr(there, key.name) != getattr(manifest, key.name)]
            if differs:
                given = manifest.source
                source = "the manifest given in Python" if given in (None, path.resolve()) else given
                raise FileExistsError("\n".join([
                    f"{name}: {path} says something other than {source}:", *differs,
                    "The file was not changed. Edit or delete that file."]))
            text = None
        new[name] = text
    return new


def _label_file(root: Path, clip: str) -> Path:
    rig, _, action = clip.partition(SEPARATOR)
    return root / "clips" / rig / f"{action}.yaml"


def _checked_splits(splits, root: Path, names: Collection[str]) -> dict[str, str]:
    """``splits`` as plain strings, checked against the characters ``names`` and the label files. Writes nothing."""
    if not isinstance(splits, Mapping):
        raise TypeError(f"`splits` takes a mapping from a clip's id to its split, not a `{type(splits).__name__}`")
    for clip, split in splits.items():
        if not isinstance(split, str) or not split:
            raise TypeError(f"`splits[{clip!r}]` must be the name of a split, not {split!r}")

    def names_a_clip(clip) -> bool:
        if not isinstance(clip, str) or SEPARATOR not in clip:
            return False
        rig, _, action = clip.partition(SEPARATOR)
        # One plain file name, so that no path is read outside the character's folder.
        return rig in names and action not in ("", ".", "..") and Path(action).name == action

    if wrong := [clip for clip in splits if not names_a_clip(clip)]:
        raise ValueError(f"`splits` names no clip: {', '.join(map(repr, wrong))}. A clip's id is "
                         f"`<Rig>{SEPARATOR}<action>`, and the character must be one this call prepares.")
    conflicts = []
    for clip, split in splits.items():
        path = _label_file(root, clip)
        if not path.is_file():
            continue
        try:
            there = read_labels(path).get("split", "train")
        except (yaml.YAMLError, ValueError, OSError) as error:
            raise ValueError(f"{clip}: cannot read {path}: {error}") from error
        if there not in ("train", split):
            conflicts.append(f"{clip}: {path} says split {there!r}, {str(split)!r} given")
    if conflicts:
        raise FileExistsError("\n".join([*conflicts, "No file was changed. Edit the label file, or give its split."]))
    # `join` makes a plain `str` of a NumPy string or a string enum, which `yaml.safe_dump` refuses.
    return {"".join(clip): "".join(split) for clip, split in splits.items()}


def _write_splits(splits: dict[str, str], root: Path, result: PrepareResult) -> None:
    """Write each split into its clip's label file, between the two stages; an unknown clip writes none."""
    unknown, rigs = [], []
    for clip in splits:
        rig, _, action = clip.partition(SEPARATOR)
        stems = sorted(path.stem for path in (root / "clips" / rig).glob("*.bvh"))
        if action in stems:
            continue
        rigs.append(rig)
        reason = result.dropped.get(f"{rig}-{action}") or result.dropped.get(rig)
        windows = [f"{rig}{SEPARATOR}{stem}" for stem in stems if re.fullmatch(re.escape(action) + r"_w\d{3,}", stem)]
        near = [f"{rig}{SEPARATOR}{stem}" for stem in difflib.get_close_matches(action, stems)]
        if not reason and windows:
            reason = f"the clip was cut into {', '.join(windows)}"
        if not reason:
            reason = f"did you mean {', '.join(near)}?" if near else "no such clip"
        unknown.append(f"{clip}: {reason}")
    if unknown:
        # The exception takes the place of `result`, whose warnings can hold the cause.
        warned = [line for line in result.warnings if line.startswith(tuple(f"{rig}{end}" for rig in rigs
                                                                             for end in ("/", ": ")))]
        if warned:
            unknown += ["The preparation warned:", *warned]
        raise ValueError("\n".join([*unknown, "No split was written, and the features and the index were not built "
                                              "again. Correct `splits` and prepare again."]))
    for clip, split in splits.items():
        path = _label_file(root, clip)
        if not path.is_file():
            write_labels(path, {"split": split, "action": clip.partition(SEPARATOR)[2]})
        elif read_labels(path).get("split", "train") != split:
            write_labels(path, {"split": split}, relabel=True)


def prepare_clips(data, rigs: list[str] | None = None) -> PrepareResult:
    """Stage 1 over every rig under the dataset's ``paths.rigs`` (or those of ``rigs`` among them).

    A rig that fails is a warning, and its earlier files stay. With ``clips:`` ops, what they dropped
    is also written to ``<paths.root>/dropped.json``. No character raises `NoCharacterError`.
    """
    names = _characters(Path(data.paths.rigs), rigs)
    result = PrepareResult(rigs=names)
    for name in names:
        print(f"{name}:")
        try:
            manifest = SkeletonManifest.load(Path(data.paths.rigs) / name / "manifest.yaml")
            written, warnings, frames = prepare_rig(manifest, data, result.dropped, result.prepared)
        except Exception as error:  # noqa: BLE001 - one rig must not abort the corpus; its earlier files stay
            written, warnings, frames = 0, [f"{name}: {type(error).__name__}: {error}"], 0
        print(f"  wrote {written} clips -> {Path(data.paths.root) / 'clips' / name}")
        result.clips += written
        result.frames += frames
        result.warnings.extend(warnings)
    if data.clips:
        root = Path(data.paths.root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "dropped.json").write_text(json.dumps(result.dropped, indent=2, sort_keys=True) + "\n")
    return result


def prepare(
    config, rigs: list[str] | None = None,
    manifests: Iterable[str | Path | Mapping | SkeletonManifest] | None = None,
    splits: Mapping[str, str] | None = None,
) -> tuple[PrepareResult, BuildResult]:
    """Both stages over a decoded `configs/build.yaml` (`poseydon.config.CorpusConfig`).

    ``manifests`` is one manifest per character, each a mapping with the keys of the file, a `SkeletonManifest`
    or a file. Each is written as ``<paths.rigs>/<Rig>/manifest.yaml``; a file already there that says something
    else raises `FileExistsError`. The characters already in the folder are prepared too, and ``rigs`` names
    fewer, though each given manifest is written. A manifest taken from a loaded `Rig` carries the contact
    thresholds of its dataset. No character raises `NoCharacterError` (a `FileNotFoundError`).

    ``splits`` maps a clip's id (``"<Rig>__<action>"``) to the name of its split, which is written into the clip's
    label file ``<paths.root>/clips/<Rig>/<action>.yaml``, whose other keys stay. Only the split ``train`` is
    trained on; a clip that ``splits`` does not name keeps its split, ``train`` when new. The statistics of a
    character are still fitted on all its clips, held out or not. A label file that names another split than
    ``train`` and than the given one raises `FileExistsError`. An id that is no clip raises `ValueError`; for an
    unknown action only after stage 1, because only then the clips are known, and stage 2 then does not run.
    """
    config.check()
    folder, root = Path(config.data.paths.rigs), Path(config.data.paths.root)
    new = {} if manifests is None else _new_manifests(manifests, folder)
    # Checked before a file is written, so that a refused call writes nothing.
    given = [name for name in new if rigs is None or name in rigs]
    names = {*_characters(folder, rigs, given=given), *given}
    held = {} if splits is None else _checked_splits(splits, root, names)
    for name, text in new.items():
        if text is not None:
            (folder / name).mkdir(parents=True, exist_ok=True)
            (folder / name / "manifest.yaml").write_text(text)
    clips = prepare_clips(config.data, rigs)
    _write_splits(held, root, clips)
    return clips, build_all(BuildConfig.from_config(config), rigs=rigs)


def _sanity_check(
    manifest: SkeletonManifest, clips_dir: Path,
    bone_relative: dict[str, np.ndarray] | None, chain: PrepareChain, cropped: set[str] = frozenset(),
) -> list[str]:
    """Print diagnostics for the written files; warn (not fail) if one looks off.

    Reads the BVHs back off disk rather than re-deriving them in memory, so
    anything the write/read round trip itself breaks shows up here too. Checks
    that belong to a stage the chain lacks (the rest skeleton facing needs
    `face_rest_axis`) are skipped for it.
    """
    stages = {stage.name: stage for stage in chain.stages}
    warnings: list[str] = []
    written = sorted(clips_dir.glob("*.bvh"))
    if not written:
        return warnings

    # The identity check below only holds at the rest frame, so this reads back the rest source's own clip, under
    # `rest_action`'s slug (the one source of truth for it; a rig without `rest_pose:` has `bind_pose.bvh`), not a
    # re-derived copy of that rule.
    subject = clips_dir / f"{rest_action(manifest)}.bvh"
    if not subject.is_file():
        # Falling back silently would measure facing/identity on an
        # arbitrary clip and report plausible-looking numbers under a slug
        # drift -- name both files so the substitution is visible.
        warnings.append(
            f"{manifest.name}: expected rest clip {subject.name} is missing "
            f"from {clips_dir}; sanity-checking {written[0].name} instead"
        )
        subject = written[0]

    # Checked in the rest-relative view, where identity is the rest pose: a
    # bone-relative corpus is undone first (the identity on any other).
    anim = BVH.read(subject).to_animation()
    if bone_relative is not None:
        anim = BoneRelative().invert(anim, bone_relative)
    resolved = resolve(manifest, anim.names)
    label = f"  [{manifest.name}] {subject.name}"

    # Motion and rest geometry must BOTH face +Z; checking only the first
    # leaves a rig whose Edit-Mode skeleton still points the old way.
    def facing_dot(positions: np.ndarray, facing_indices) -> float:
        """How well ``positions``' forward axis agrees with +Z. 1.0 is exact."""
        across = np.zeros(3)
        for right, left in facing_indices:
            across += positions[right] - positions[left]
        across = across / np.linalg.norm(across)
        forward = np.cross(np.array([0.0, 1.0, 0.0]), across)
        # `extra_yaw_deg` turns the pairs' forward into the rig's (a snake's pair
        # runs along its head); undo it so the check reads the rig's own facing.
        yaw = euler_to_quat(np.array([0.0, manifest.extra_yaw_deg, 0.0]), "ZYX")
        forward = quat_apply(quat_inverse(yaw), forward)
        return float(np.dot(forward / np.linalg.norm(forward), _TARGET_FORWARD))

    # `facing: null`: nothing below about facing or upright applies
    faced = bool(resolved.facing_indices)
    posed_dot = facing_dot(anim.global_positions()[0], resolved.facing_indices) if faced else 1.0
    def rest_skeleton_positions(anim) -> np.ndarray:
        """``(J, 3)`` joint positions of the REST skeleton: OFFSETs, no rotations."""
        positions = np.zeros((anim.n_joints, 3))
        for joint in range(1, anim.n_joints):
            positions[joint] = positions[anim.parents[joint]] + anim.offsets[joint]
        return positions

    # UniMate grounds before trimming, so a cropped clip may sit above y = 0.
    for clip in written if "ground_clip" in stages else ():
        if clip.stem in cropped or clip.stem == rest_action(manifest):
            continue
        low = float(BVH.read(clip).to_animation().global_positions()[..., 1].min())
        if abs(low) > 1e-4:
            warnings.append(f"{manifest.name}/{clip.stem}: lowest joint is at y = {low:.5f}, not 0")
    scale = stages.get("scale")
    if scale is not None and scale.mode == "diameter":
        diameter = tree_diameter(anim.offsets, anim.parents)
        if abs(diameter - scale.target) > 1e-3 * scale.target:
            warnings.append(f"{manifest.name}: rest diameter is {diameter:.4f}, not {scale.target}")
    # Upright, or a wrong or missing `up_axis:` in the manifest: on its side the hips/shoulders right-to-left axis
    # turns vertical, upside down the feet sit above them. Read on the posed rest frame: without `rest_relative`
    # (`--data unimate`) the rest rotations carry the shape and the offsets alone are not the rest pose.
    if not faced:
        print(f"{label} no facing pair: left as it stands")
    else:
        pose = anim.global_positions()[0]
        across = sum(pose[r] - pose[l] for r, l in resolved.facing_indices)
        sideways = abs(across[1]) / np.linalg.norm(across)
        extent = np.ptp(pose, axis=0).max()
        body = pose[[j for pair in resolved.facing_indices for j in pair], 1].mean()
        feet = pose[list(resolved.foot_indices), 1].mean() if resolved.foot_indices else body
        if sideways > 0.5 or feet - body > 0.1 * extent:
            warnings.append(
                f"{manifest.name}: rest frame is not upright (right-left axis "
                f"{sideways:.2f} vertical, feet {(feet - body) / extent:+.2f} of extent "
                "above hips/shoulders); check `up_axis` and the facing pairs in the manifest"
            )
        # The rest skeleton faces +Z only where `face_rest_axis` turned it.
        checks = [("frame-0 pose", posed_dot)]
        if "face_rest_axis" in stages:
            checks.append(("rest skeleton", facing_dot(rest_skeleton_positions(anim), resolved.facing_indices)))
        print(f"{label} " + "   ".join(f"{what} forward . +Z = {value:.4f}" for what, value in checks))
        for what, value in checks:
            if value < 0.99:
                warnings.append(
                    f"{manifest.name}: {what} is not aligned to +Z ({value:.4f}) in "
                    f"{subject.name}"
                )

    # Every joint but the root (which carries `FaceAxis`'s turn) reads as identity at the rest frame. Only
    # `rest_relative` makes it so: a chain without it (`--data unimate`, whose bind pose keeps its joints' own
    # frames) skips the check.
    if "rest_relative" in stages:
        identity_err = float(
            np.abs(np.abs((anim.rotations[0, 1:] * QUAT_IDENTITY).sum(axis=-1)) - 1.0).max()
        )
        print(f"{label} T-pose frame max |1 - dot(rot, identity)| = {identity_err:.4f}")
        if identity_err > 1e-3:
            warnings.append(
                f"{manifest.name}: T-pose frame does not read as identity after bind "
                f"removal (max deviation {identity_err:.4f})"
            )

    return warnings
