"""The four build passes: clip, skeleton, stats, index.

Every file here has exactly one writer. Stage 1 owns preproc.npz and
the prepared BVH; this stage owns skeleton.npz, stats.npz, the clip .npz and the
index. Only stats.npz depends on the feature schema, so changing `features:`
re-runs one pass over already-prepared motion rather than rebuilding a corpus.
With an explicit `out`, this stage puts a copy of `preproc.npz` and `manifest.yaml` there.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from poseydon.build.corpus import CORPORA, PerRigDirectory, read_labels, rest_action, write_labels
from poseydon.build.index import ClipRecord, CorpusIndex, clip_id
from poseydon.build.names import JOINT_NAMES, Humanize
from poseydon.build.prepare import RigTransform
from poseydon.core.skeleton import SkeletonManifest, contact_defaults, resolve
from poseydon.data.normalize import BlockPolicy, Normalizer
from poseydon.features import extract_features
from poseydon.features.reduce import (
    DEFAULT_RULES,
    DropEndSites,
    DropStill,
    ReduceRule,
    apply_reduction,
    build_reduction,
    load_rules,
    load_still,
    reduction_layout,
    rule_entries,
    rules_from,
    still_joints,
)
from poseydon.io.bvh import BVH


@dataclass(frozen=True)
class BuildConfig:
    #: the prepared corpus this reads
    root: Path
    schema: tuple[str, ...]
    corpus: PerRigDirectory
    names: Humanize
    normalize: tuple[BlockPolicy, ...]
    #: Where clips are written, and with an explicit `out` every other stage-2 file too. Defaults to `root`; tests point it
    #: at a tmp_path so a test never mutates the corpus another test reads.
    out: Path | None = None
    #: Each rig's directory: its manifest and stage 1's `preproc.npz` are read here. Defaults to `root/rigs`.
    rigs: Path | None = None
    #: Where the index is written. Defaults to `out/index.jsonl`.
    index: Path | None = None
    #: The dataset's `reduce:` rules, in order; recorded in `skeleton.npz`.
    reduce: tuple[ReduceRule, ...] = DEFAULT_RULES
    #: The dataset's `labels.contact`, the thresholds `foot_contact` reads.
    contact: Mapping | None = None
    relabel: bool = False
    #: Where `skeleton.npz` and `stats.npz` go: `rigs`, or `out/rigs` with an explicit `out`, beside copies of
    #: `manifest.yaml` and `preproc.npz`.
    rig_out: Path = field(init=False, repr=False)

    @classmethod
    def from_config(cls, config, out: Path | None = None, relabel: bool = False) -> BuildConfig:
        """From a decoded `configs/build.yaml` (`poseydon.config.CorpusConfig`)."""
        data, features = config.data, config.features
        return cls(
            root=Path(data.paths.root),
            schema=tuple(features.blocks),
            corpus=CORPORA.build(data.corpus),
            names=JOINT_NAMES.build(data.labels.joint_names),
            normalize=tuple(features.normalize),
            out=out,
            rigs=Path(data.paths.rigs),
            index=Path(data.paths.index) if out is None else None,
            reduce=rules_from(data.reduce),
            contact=data.labels.contact and dataclasses.asdict(data.labels.contact),
            relabel=relabel,
        )

    def __post_init__(self) -> None:
        explicit = self.out is not None
        root = Path(self.root)
        out = Path(self.out) if explicit else root
        rigs = Path(self.rigs) if self.rigs is not None else root / "rigs"
        index = Path(self.index) if self.index is not None else out / "index.jsonl"
        rig_out = out / "rigs" if explicit else rigs
        for name, value in (("root", root), ("out", out), ("rigs", rigs), ("index", index), ("rig_out", rig_out)):
            object.__setattr__(self, name, value)

    def manifest(self, rig: str) -> SkeletonManifest:
        return SkeletonManifest.load(self.rigs / rig / "manifest.yaml", contact_defaults(self.contact))

    def transform(self, rig: str) -> RigTransform:
        return RigTransform.load(self.rigs / rig / "preproc.npz")


@dataclass
class BuildResult:
    clips: int = 0
    rigs: int = 0
    #: Non-fatal notices that do not withhold any artefact.
    #: A non-empty `warnings` list must never, by itself, fail the build.
    warnings: list[str] = field(default_factory=list)
    #: Rigs (or the index pass) that raised and produced NO artefact for that step. Unlike `warnings`,
    #: `poseydon prepare` exits non-zero exactly when this is non-empty (or no clip was written), so a rig that merely
    #: warns (Camel, Goat) must never land here.
    failures: list[str] = field(default_factory=list)


def build_clips(config: BuildConfig, rig: str) -> int:
    """Prepared BVH -> arrays, plus THIS clip's facing quaternion.

    The facing is clip-scoped and unrecoverable from a file that already faces
    +Z, so folding the wrong clip's rotation in would be invisible until someone
    tried to un-prepare a generated clip.
    """
    recorded = config.transform(rig)
    out_dir = config.out / "clips" / rig
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for path in config.corpus.clips(config.root, rig):
        action = path.stem
        anim = BVH.read(path).to_animation()
        np.savez_compressed(
            out_dir / f"{action}.npz",
            rotations=anim.rotations,
            translations=anim.translations,
            offsets=anim.offsets,
            parents=anim.parents,
            names=np.array(anim.names),
            fps=np.float64(anim.fps),
            facing=recorded.clip_params[action]["face_axis"]["rotation"],
        )
        write_labels(
            out_dir / f"{action}.yaml",
            {"split": "train", "action": action},
            relabel=config.relabel,
        )
        written += 1
    return written


def build_skeleton(config: BuildConfig, rig: str) -> None:
    """Write ``skeleton.npz``: the rig's offsets, parents, names and reduction map, and stage 1's rig constants.

    The offsets come from the prepared rest clip, which `rest_action` names. Prepared clips of one rig share
    their offsets, so any clip would give the same. With an `out` apart from `rigs`, the rig's `manifest.yaml`
    and `preproc.npz` are copied beside it.
    """
    manifest = config.manifest(rig)
    rest = BVH.read(
        config.root / "clips" / rig / f"{rest_action(manifest)}.bvh"
    ).to_animation()

    # Must equal `build_stats`'s reduction (twin note there) or `reduction_source_of` and `stats.npz` disagree. Its
    # clip and rigid-body form differ, but `_next_removal` reads only `norm(offsets)`, `parents` and `names`, which
    # neither changes. Still joints are measured once, here over every clip and recorded, so all reductions share them.
    still = still_joints(
        [
            BVH.read(path).to_animation().as_rigid_body(joint_translation="drop")
            for path in config.corpus.clips(config.root, rig)
        ],
        next((rule.degrees for rule in config.reduce if isinstance(rule, DropStill)), None),
        protected=[*manifest.foot_joints, *(n for pair in manifest.facing for n in (pair.right, pair.left))],
        tolerance=next((rule.tolerance for rule in config.reduce if isinstance(rule, DropEndSites)), 1e-8),
    )
    reduction = build_reduction(rest, config.reduce, layout=reduction_layout(config.schema), still=still)
    rig_params = config.transform(rig).rig_params

    payload: dict[str, np.ndarray] = {
        "offsets": rest.offsets,
        "parents": rest.parents,
        "names": np.array(rest.names),
        "humanized": np.array(config.names(rest.names)),
        "reduction_source_of": np.array(reduction.source_of),
        "reduction_source_names": np.array(reduction.source_names),
        "reduction_still_names": np.array(list(still), dtype="<U64"),
        "reduction_still_rotations": np.array(list(still.values())).reshape(-1, 4),
        "reduction_rules": np.array(json.dumps(rule_entries(config.reduce))),
        "rest_action": np.array(rest_action(manifest)),
    }
    # Fold stage 1's rig constants in, so the training-facing file is
    # self-contained and stage 2 can be re-run without Blender.
    for stage, params in rig_params.items():
        for key, value in params.items():
            array = np.array(json.dumps(value)) if key == "source_channels" else np.asarray(value)
            # `RestRelative.fit` boxes `names` into an object array; unlike `source_channels` it is not ragged, so keep the
            # object dtype out of the training-facing file.
            if stage == "rest_relative" and key == "names" and array.dtype == object:
                array = array.astype("<U")
            payload[f"prepare/{stage}/{key}"] = array

    out = config.rig_out / rig
    out.mkdir(parents=True, exist_ok=True)
    # `skeleton.npz` holds this preproc.npz's constants, so the two go together and `out` is a whole corpus.
    for name in ("manifest.yaml", "preproc.npz"):
        source, copy = config.rigs / rig / name, out / name
        if not (copy.exists() and copy.samefile(source)):
            copy.unlink(missing_ok=True)
            shutil.copyfile(source, copy)
    np.savez_compressed(out / "skeleton.npz", **payload)


def build_stats(config: BuildConfig, rig: str) -> None:
    """The one schema-dependent artefact."""
    manifest = config.manifest(rig)
    out = config.rig_out / rig
    with np.load(out / "skeleton.npz", allow_pickle=True) as data:
        still = load_still(data)
        rules = load_rules(data)
    arrays, spec = [], None
    for path in config.corpus.clips(config.root, rig):
        anim = BVH.read(path).to_animation().as_rigid_body(joint_translation="drop")
        # Rigid-body form and a different clip per iteration, unlike `build_skeleton`'s rest clip; neither changes the
        # `norm(offsets)`, `parents` and `names` removal selects on, so each equals `skeleton.npz`'s (argued there).
        reduction = build_reduction(anim, rules, layout=reduction_layout(config.schema), still=still)
        reduced = apply_reduction(anim, reduction)
        features, spec = extract_features(
            reduced, resolve(manifest, reduced.names), config.schema
        )
        arrays.append(features)

    if spec is None:
        raise ValueError(f"{rig}: no prepared clips, so no statistics to fit")
    if sum(len(a) for a in arrays) == 0:
        # An earlier build's file would be read as this build's, so it goes first.
        (out / "stats.npz").unlink(missing_ok=True)
        raise ValueError(
            f"{rig}: no training clip: none of its clips has the two frames a velocity needs, so no statistics to fit"
        )

    out.mkdir(parents=True, exist_ok=True)
    Normalizer.fit(arrays, spec, list(config.normalize)).save(out / "stats.npz")


def _split_of(label_path: Path, warnings: list[str] | None) -> str:
    """One clip's authored split, or `"train"` -- never an exception.

    `split` reaches `index.jsonl` verbatim and the read path filters on it by
    string equality, so a non-string (`split:` with no value parses as `None`;
    `split: 42` as an int) would write a row no split can ever select. Both
    that and an unparseable file degrade to the default and a warning.
    """
    try:
        split = read_labels(label_path).get("split", "train")
    except Exception as error:  # noqa: BLE001 - a bad label file is not a bad corpus
        _warn(warnings, f"{label_path}: {type(error).__name__}: {error}; using split=train")
        return "train"
    if not isinstance(split, str):
        _warn(warnings, f"{label_path}: split must be a string, got {split!r}; using split=train")
        return "train"
    return split


#: Shortest clip the index takes: velocity features need two frames.
MIN_CLIP_FRAMES = 2


def _warn(warnings: list[str] | None, message: str) -> None:
    if warnings is None:
        print(f"warning: {message}", flush=True)
    else:
        warnings.append(message)


def build_index(config: BuildConfig, warnings: list[str] | None = None) -> CorpusIndex:
    """Write the index: one flat row per clip of at least `MIN_CLIP_FRAMES` frames, with ``tags`` joined from the rig's manifest.

    ``split`` comes from the clip's OWN label file, so an edited label file reaches the index; without the key it is
    ``"train"``. A label file that cannot be read, or whose split is no string, gives ``"train"`` too, with a line in
    ``warnings`` (printed when it is None): one bad file must not cost the whole index.
    """
    index = CorpusIndex()
    for rig in config.corpus.rigs(config.root):
        manifest = config.manifest(rig)
        for path in sorted((config.out / "clips" / rig).glob("*.npz")):
            with np.load(path) as data:
                n_frames = int(data["rotations"].shape[0])
                fps = float(data["fps"])
            if n_frames < MIN_CLIP_FRAMES:
                # A one-frame clip (an authored `__TPOSE_authored.bvh`) is a rest
                # pose, not motion: velocity needs two frames, so it has no
                # feature frame to train on. Its file stays, for the rest pose.
                _warn(warnings, f"{rig}/{path.stem}: {n_frames} frame(s), left out of the index")
                continue
            split = _split_of(path.with_suffix(".yaml"), warnings)
            original_fbx = manifest.artifacts.fbx
            index.add(
                ClipRecord(
                    clip_id=clip_id(rig, path.stem),
                    skeleton=rig,
                    action=path.stem,
                    split=split,
                    n_frames=n_frames,
                    fps=fps,
                    path=str(Path("clips") / rig / path.name),
                    tags=tuple(manifest.tags),
                    original_fbx=str(original_fbx) if original_fbx is not None else None,
                )
            )
    index.save(config.index)
    return index


def build_all(
    config: BuildConfig,
    rigs: list[str] | None = None,
    stats_only: bool = False,
) -> BuildResult:
    """Run the passes over every rig (``rigs``, or all), then the index, and collect the failures.

    A rig that raises goes to ``result.failures``, and the next rig goes on. The index pass runs once, after the rigs, and
    its failure goes there too. ``result.warnings`` holds what withholds no artefact. ``stats_only`` fits the statistics
    alone: no clip, skeleton or index is written.
    """
    result = BuildResult()
    for rig in rigs or config.corpus.rigs(config.root):
        try:
            if not stats_only:
                result.clips += build_clips(config, rig)
                build_skeleton(config, rig)
            build_stats(config, rig)
            result.rigs += 1
        except Exception as error:  # noqa: BLE001 - collect, don't abort the corpus
            result.failures.append(f"{rig}: {type(error).__name__}: {error}")

    if not stats_only:
        try:
            build_index(config, result.warnings)
        except Exception as error:  # noqa: BLE001 - collect, don't discard a completed build
            result.failures.append(f"index: {type(error).__name__}: {error}")
    return result

