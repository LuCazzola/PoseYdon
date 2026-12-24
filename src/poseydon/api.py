"""The quickstart as Python: the work behind the commands `prepare`, `train`, `sample`, `export` and `judge`.

`prepare`, `train` and `sample` take the config their command loads (`poseydon.config.load`, same ``--key value`` overrides)::

    run = train(load(TrainConfig, "train", ["--data", "truebones"]))
    clips = sample(load(SampleConfig, "sample", ["--data", "truebones"]), checkpoint=run / "checkpoints" / "last.ckpt")
    export(clips[0], corpus="data/truebones", rig="Dog", out="dog.bvh", representation="source")

`prepare` also takes ``manifests=``, each character's manifest from code, and ``splits=``, which holds clips out of
training.

`judge` takes ``.npz`` and ``.bvh`` clips; `calibrate` measures its thresholds on a corpus. `judge_checkpoint` generates
clips from a checkpoint (`newest_checkpoint` finds one) and judges them; `counts` sums the verdicts per judge.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from poseydon.build.run import prepare

__all__ = [
    "calibrate",
    "counts",
    "export",
    "judge",
    "judge_checkpoint",
    "newest_checkpoint",
    "prepare",
    "sample",
    "train",
]


def train(config, out: str | Path = "runs", resume: str | Path | None = None, progress_bar: bool = True) -> Path:
    """Train under a decoded `poseydon.config.TrainConfig`; returns the run's directory inside ``out``.

    The run directory is named from the config, not the clock, so a resume lands back in it; a fresh run
    into one that holds checkpoints raises `FileExistsError` rather than overwrite its recipe.
    """
    config.check()
    import lightning as L

    from poseydon.training.build import (
        build_callbacks,
        build_datamodule,
        build_logger,
        build_module,
        build_validation,
        run_name,
    )
    from poseydon.training.recipe import write_recipe

    run_dir = Path(out) / run_name(config)
    if resume is None and any((run_dir / "checkpoints").glob("*.ckpt")):
        raise FileExistsError(f"{run_dir} holds a trained run: resume it, or train into another directory")

    L.seed_everything(config.seed, workers=True)
    data = build_datamodule(config)
    module = build_module(config, feature_dim=data.train_dataset.spec.dim)

    # The module also carries the recipe into every checkpoint, so one moved away from its run stays self-describing.
    print(f"wrote {write_recipe(config, run_dir)}")

    logger = build_logger(config, run_dir)
    # Retargeting is the task and training loss does not measure it; the pairs are fixed clips, not a split.
    validation = build_validation(config, run_dir, data.train_dataset)
    trainer = L.Trainer(
        max_steps=config.trainer.max_steps,
        accelerator=config.trainer.accelerator,
        devices=config.trainer.devices,
        precision=config.trainer.precision,
        log_every_n_steps=config.trainer.log_every_n_steps,
        gradient_clip_val=config.trainer.gradient_clip_val,
        default_root_dir=str(run_dir),
        # LearningRateMonitor cannot run without a logger, so the callbacks are told whether one exists.
        callbacks=build_callbacks(run_dir, logger, validation),
        # None means no `WANDB_API_KEY`; `False` tells Lightning to log nowhere rather than fall back to its default.
        logger=logger or False,
        enable_progress_bar=progress_bar,
        # A corpus with no validation split should not have one invented for it.
        limit_val_batches=1.0 if data.has_validation else 0,
        num_sanity_val_steps=2 if data.has_validation else 0,
    )
    trainer.fit(module, datamodule=data, ckpt_path=None if resume is None else str(resume))
    return run_dir


def sample(
    config,
    checkpoint: str | Path | None = None,
    out: str | Path = "samples",
    render: bool = False,
    zoom: float = 1.0,
) -> list[Path]:
    """Generate ``config.n_samples`` clips under a decoded `poseydon.config.SampleConfig` into ``out``.

    Returns one file per sample: its ``.anim.npz`` (what `export` reads, written beside a BVH of it), or
    its ``.positions.npy`` when the reconstruction yields no rotations. The clips ``config.operation`` names
    are loaded through `Operation.bind`, and an operation that fixes the rig (``inbetween``) samples on it.
    Raises `ValueError` when the
    checkpoint's recorded recipe disagrees with ``config``, `LookupError` when the corpus has no clip of
    the skeleton. No checkpoint samples from an untrained model.
    """
    config.check()
    import numpy as np
    import torch

    from poseydon.core.registry import entry_of
    from poseydon.data.collate import collate
    from poseydon.io.bvh import BVH
    from poseydon.ops.base import OPERATIONS
    from poseydon.ops.retarget_run import _resolve, _whole_clip, subject_of
    from poseydon.pipeline import MotionPipeline
    from poseydon.training.build import build_dataset

    # A user's operation or conditioner may draw from torch when it is built.
    torch.manual_seed(config.seed)
    pipe = MotionPipeline.from_config(config, checkpoint)
    dataset = build_dataset(config)
    operation = OPERATIONS.build(config.operation)
    if config.skeleton and operation.rig and config.skeleton != operation.rig:
        raise ValueError(f"the operation samples on {operation.rig} and `skeleton` asks for {config.skeleton}")
    operation.bind(lambda clip: collate([_whole_clip(dataset, _resolve(dataset, clip))] * config.n_samples))
    skeleton = operation.rig or config.skeleton or dataset.records[0].skeleton
    subject = subject_of(dataset, skeleton)
    samples = pipe.run(operation, subject, frames=config.n_frames, samples=config.n_samples, seed=config.seed)

    reference = subject.template
    method = entry_of(pipe.reconstruct)["type"]
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, one in enumerate(samples):
        positions, anim = one.positions, one.anim
        stem = out_dir / f"{skeleton}__sample_{i:03d}"
        np.save(f"{stem}.positions.npy", positions)
        if anim is None:
            written.append(Path(f"{stem}.positions.npy"))
            print(f"wrote {stem}.positions.npy  (`{method}` yields no rotations, so no BVH)")
        else:
            # The animation exactly as generated: the BVH has no channels for a leaf.
            anim.save(f"{stem}.anim.npz")
            BVH.from_animation(anim).write(f"{stem}.bvh")
            written.append(Path(f"{stem}.anim.npz"))
            print(f"wrote {stem}.anim.npz, {stem}.bvh  (reconstruct={method})")

        if render:
            from poseydon.io.render import render_skeleton

            render_skeleton(
                f"{stem}.mp4", reference.parents, positions,
                fps=round(reference.fps), title=f"{skeleton}  ({method})", zoom=zoom,
            )
            print(f"wrote {stem}.mp4")
    return written


def export(
    input: str | Path,
    corpus: str | Path,
    rig: str,
    out: str | Path,
    representation: str = "prepared",
    format: str = "bvh",
    facing_from: str | None = None,
    layout: str = "rot6d_joint",
    bare_skeleton: bool = False,
    rigs_dir: str | Path | None = None,
) -> Path:
    """Write a ``.anim.npz`` or BVH onto ``rig`` of the prepared ``corpus`` as ``format`` (bvh, fbx or glb) at ``out``.

    ``representation="source"`` restores the rig's own space and channels; ``"prepared"`` keeps the corpus's.
    An FBX or GLB carries the rig's mesh, so ``format`` must be its rest asset's. ``bare_skeleton`` writes the
    animation as a BVH with no rig at all. ``rigs_dir`` is the corpus's rig folder (a data config's
    ``paths.rigs``), ``<corpus>/rigs`` when not given. Raises `ValueError` for a combination that cannot be written.
    """
    from poseydon.core.animation import Animation
    from poseydon.export import RigRecord
    from poseydon.io.bvh import BVH

    path = Path(input)
    # A `.anim.npz` is the animation exactly as saved; a BVH has no rotation for a leaf joint.
    anim = BVH.read(path).to_animation() if path.suffix.lower() == ".bvh" else Animation.load(path)
    if bare_skeleton:
        if format != "bvh":
            raise ValueError("a bare skeleton is written as BVH only: an FBX or GLB always carries the rig's mesh")
        BVH.from_animation(anim).write(out)
        return Path(out)
    record = RigRecord.load(corpus, rig, layout=layout, rigs_dir=rigs_dir)
    if path.suffix.lower() == ".bvh" and tuple(anim.names) == record._model_names:
        print(
            "warning: a model-view BVH has no rotation for its leaves (Dog's ears, "
            "tail tip), so they export at rest; pass the `.anim.npz` beside it instead",
            file=sys.stderr,
        )
    if format in ("fbx", "glb"):
        asset = record.asset
        if asset.suffix.lower() != f".{format}":
            raise ValueError(f"{rig}'s rest asset is {asset.name}: export it as {asset.suffix[1:].lower()} "
                             "(there is no FBX/GLB conversion)")
        # The asset is in source space; a prepared clip is placed in canonical space.
        space = None
        if representation == "source":
            anim = record.restore(anim, facing_from=facing_from)
        else:
            anim, space = record.placement(anim, facing_from=facing_from)
        if format == "glb":
            from poseydon.io.gltf import GLB
            fixed = record.held(anim.n_frames, facing_from) if representation == "source" else record.fixed
            GLB.from_animation(anim, asset, space, fixed).write(out)
        else:
            from poseydon.io.fbx import FBX
            FBX.from_animation(anim, asset, space, record.fixed).write(out, embed_textures=True)
    else:
        if representation == "source":
            anim = record.restore(anim, facing_from=facing_from)
        channels = record.source_channels if representation == "source" else None
        # With no user BVH layout to honour, a leaf keeps its rotation (an FBX or GLB source gives it one).
        BVH.from_animation(anim, channels=channels, leaf_rotations=channels is None).write(out)
    return Path(out)


def judge(
    clips: Iterable[str | Path],
    corpus: str | Path,
    rig: str | None = None,
    *,
    layout: str = "rot6d_joint",
    representation: str | None = None,
    rigs_dir: str | Path | None = None,
    thresholds: str | Path | Mapping | None = None,
    not_judged: list | None = None,
) -> list[dict]:
    """Every registered judge's verdict on each of ``clips`` (``.npz`` or BVH), with no reference clip: one ``{"clip",
    "judge", "value", "threshold", "pass"}`` per clip and judge, clips in the order given and judges by name
    (`poseydon.judge.JUDGES`). A clip that is not finite has the value None and does not pass. A judge with nothing to measure
    on the rig gives no verdict; the list ``not_judged``, if given, gets a ``{"clip", "judge", "reason"}`` for it.

    ``rig`` is the clips' rig in the prepared ``corpus``; without it, each file's name gives it (``<rig>__...`` from
    `sample`, ``...__to__<rig>`` from ``retarget``), else its folder's. ``representation`` is the clips' space, ``"prepared"``
    or ``"source"``; without it, an ``.npz`` is prepared and a BVH is found out from its joints and size. ``layout`` and
    ``rigs_dir`` are `export`'s. ``thresholds`` is what `calibrate` returns, or a file of it; a judge it does not name
    keeps its own. Raises `ValueError` for a file that cannot be judged, with no verdict on the others."""
    from poseydon.judge import stands_in_source
    from poseydon.rig import Rig

    if representation not in (None, "prepared", "source"):
        raise ValueError(f"representation is `prepared` or `source`, not {representation!r}")
    if isinstance(clips, (str, Path)):
        clips = [clips]
    folder = Path(rigs_dir) if rigs_dir is not None else Path(corpus) / "rigs"
    judges = _judges(thresholds)
    rigs: dict[str, Rig] = {}
    if rig is None:
        known = sorted((m.parent.name for m in folder.glob("*/manifest.yaml")), key=len, reverse=True)
    verdicts, left_out = [], []
    for path in map(Path, clips):
        if path.suffix.lower() not in (".bvh", ".npz"):
            raise ValueError(f"{path}: a clip to judge is a `.npz` or a `.bvh` file")
        name = rig if rig is not None else _rig_of(path, known)
        anim = _read_motion(path)
        if name not in rigs:
            rigs[name] = Rig.load(corpus, name, blocks=(layout,), rigs_dir=rigs_dir)
        try:
            if representation is None:
                source = path.suffix.lower() == ".bvh" and stands_in_source(anim, rigs[name])
            else:
                source = representation == "source"
            verdicts += _verdicts(str(path), anim, rigs[name], judges, source)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        left_out += _unmeasured(str(path), rigs[name], judges)
    if not_judged is not None:
        not_judged.extend(left_out)
    return verdicts


def counts(verdicts: Iterable[Mapping], not_judged: Iterable[Mapping] = ()) -> dict[str, dict[str, int]]:
    """``{judge: {"clips", "passed", "failed", "not_judged"}}`` for every registered judge, by name.

    The first three count ``verdicts``; ``not_judged`` counts the judge's records in ``not_judged`` (see `judge`)."""
    from poseydon.judge import JUDGES

    totals = {name: {"clips": 0, "passed": 0, "failed": 0, "not_judged": 0} for name in JUDGES.names()}
    for verdict in verdicts:
        total = totals[verdict["judge"]]
        total["clips"] += 1
        total["passed" if verdict["pass"] else "failed"] += 1
    for record in not_judged:
        totals[record["judge"]]["not_judged"] += 1
    return totals


def newest_checkpoint(folder: str | Path) -> Path | None:
    """The ``*.ckpt`` file at any depth under ``folder`` that was modified last, or None when there is none."""
    found = [path for path in Path(folder).rglob("*.ckpt") if path.is_file()]
    return max(found, key=lambda path: (path.stat().st_mtime_ns, str(path)), default=None)


def judge_checkpoint(
    checkpoint: str | Path,
    corpus: str | Path,
    rigs: Sequence[str] | None = None,
    *,
    n_samples: int = 2,
    rigs_dir: str | Path | None = None,
    thresholds: str | Path | Mapping | None = None,
    out: str | Path | None = None,
) -> dict:
    """Generate ``n_samples`` clips per rig from the ``checkpoint`` file and judge them.

    Returns ``{"checkpoint", "verdicts", "skipped": {rig: reason}, "not_judged"}``; the verdicts and the ``not_judged``
    records, of the generated clips, are `judge`'s. ``rigs`` defaults to
    every rig of the corpus's index: one of those that cannot be sampled is skipped, a given one raises `ValueError`.
    Clip i has the seed i. A model that diverged and gives no motion fails every judge that measures the rig. With ``out``, each clip is
    saved there as ``<rig>__sample_<i>.anim.npz``. ``rigs_dir`` and ``thresholds`` are `judge`'s.
    """
    import numpy as np

    from poseydon.build.index import CorpusIndex
    from poseydon.core.skeleton import ManifestError
    from poseydon.pipeline import NEEDS_A_CLIP, MotionPipeline
    from poseydon.rig import Rig

    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, not {n_samples}")
    judges = _judges(thresholds)
    try:
        pipe = MotionPipeline.from_checkpoint(checkpoint)
    # Every type: `torch.load` raises nearly any on a file that is no checkpoint.
    except Exception as error:
        if isinstance(error, ValueError) and str(error).startswith(f"{checkpoint}:"):
            raise
        raise ValueError(f"{checkpoint}: no model can be read from it: {type(error).__name__}: {error}") from error
    pipe._refuse_autoencoder(NEEDS_A_CLIP)

    if rigs is None:
        index = Path(corpus) / "index.jsonl"
        names = sorted({record.skeleton for record in CorpusIndex.load(index).records})
        if not names:
            raise ValueError(f"{index}: no clip, so no rig to sample on")
    else:
        names = list(dict.fromkeys([rigs] if isinstance(rigs, str) else rigs))
        if not names:
            raise ValueError("`rigs` names no rig")
        folder = Path(rigs_dir) if rigs_dir is not None else Path(corpus) / "rigs"
        for name in names:
            if not (folder / name).is_dir():
                raise ValueError(f"{name}: no such rig in {folder}")

    out = None if out is None else Path(out)
    verdicts: list[dict] = []
    skipped: dict[str, str] = {}
    not_judged: list[dict] = []
    # One rig at a time, so only one is in memory.
    for name in names:
        found, clips, left_out = [], {}, []
        try:
            rig = Rig.load(corpus, name, blocks=pipe.blocks, rigs_dir=rigs_dir)
            for i in range(n_samples):
                stem = f"{name}__sample_{i:03d}"
                clip = stem if out is None else str(out / f"{stem}.anim.npz")
                try:
                    anim = pipe.generate(rig, seed=i)
                # A `ValueError` too, but of the model, not of the rig: it diverged and gave no motion.
                except np.linalg.LinAlgError:
                    found += [{"clip": clip, "judge": kind, "value": None, "threshold": one.threshold, "pass": False}
                              for kind, one in judges.items() if one.unmeasured(rig) is None]
                    left_out += _unmeasured(clip, rig, judges)
                    continue
                found += _verdicts(clip, anim, rig, judges, source=False)
                left_out += _unmeasured(clip, rig, judges)
                clips[clip] = anim
        except (ValueError, FileNotFoundError, KeyError, ManifestError) as error:
            text = error.args[0] if isinstance(error, KeyError) and error.args else error
            reason = str(text).removeprefix(f"{name}: ")
            if rigs is not None:
                raise ValueError(f"{name}: {reason}") from error
            skipped[name] = reason
            continue
        verdicts += found
        not_judged += left_out
        if out is not None and clips:
            out.mkdir(parents=True, exist_ok=True)
            for clip, anim in clips.items():
                anim.save(clip)

    if len(skipped) == len(names):
        name, reason = next(iter(skipped.items()))
        raise ValueError(
            f"no rig of {corpus} can be sampled: {len(skipped)} skipped, the first is {name}: {reason}")
    return {"checkpoint": str(checkpoint), "verdicts": verdicts, "skipped": skipped, "not_judged": not_judged}


def calibrate(corpus: str | Path, *, layout: str = "rot6d_joint", rigs_dir: str | Path | None = None) -> dict:
    """The threshold of every registered judge that judged a clip, measured on the clips of the prepared ``corpus``.

    Returns ``{"date", "percentile", "judges": {name: entry}}``, each entry `poseydon.judge.calibrate`'s; `judge`
    takes it as ``thresholds``. Every indexed clip counts, those a data config leaves out of training (``filter:``) too.
    A clip that is not finite is left out, and the entry's ``clips`` shows it. ``layout`` and ``rigs_dir`` are
    `export`'s. Raises `ValueError` for an index with no clip and for a clip that cannot be judged.

    A judge with nothing to measure on any rig it was asked about gets no entry, and the mapping then has
    ``"not_calibrated": {judge: reason}``.
    """
    from datetime import date

    from poseydon.build.index import CorpusIndex
    from poseydon.judge import JUDGES, PERCENTILE
    from poseydon.judge import calibrate as calibrate_judge

    index = Path(corpus) / "index.jsonl"
    rigs: dict[str, list[Path]] = {}
    for record in CorpusIndex.load(index).records:
        rigs.setdefault(record.skeleton, []).append(Path(corpus) / record.path)
    if not rigs:
        raise ValueError(f"{index}: no clip to calibrate on")
    values: dict[str, list] = {name: [] for name in JUDGES.names()}
    not_judged: list[dict] = []
    # One rig at a time, so only one is in memory.
    for name, clips in rigs.items():
        for verdict in judge(clips, corpus, name, representation="prepared", layout=layout, rigs_dir=rigs_dir,
                             not_judged=not_judged):
            values[verdict["judge"]].append(verdict["value"])
    reasons: dict[str, str] = {}
    for record in not_judged:
        reasons.setdefault(record["judge"], record["reason"])
    entries, not_calibrated = {}, {}
    for name, measured in values.items():
        if not measured and name in reasons:
            not_calibrated[name] = reasons[name]
            continue
        try:
            entries[name] = calibrate_judge(JUDGES.build(name), measured)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    written = {"date": date.today().isoformat(), "percentile": PERCENTILE, "judges": entries}
    if not_calibrated:
        written["not_calibrated"] = not_calibrated
    return written


def _judges(thresholds: str | Path | Mapping | None) -> dict:
    """Every registered judge by name, with its threshold from ``thresholds`` when that names it."""
    from poseydon.judge import JUDGES, read_thresholds

    given = {} if thresholds is None else read_thresholds(thresholds)
    return {name: JUDGES.get(name)(threshold=given[name]) if name in given else JUDGES.build(name)
            for name in JUDGES.names()}


def _verdicts(clip: str, anim, rig, judges: Mapping, source: bool) -> list[dict]:
    """The verdict of each of ``judges`` that measures ``rig`` on ``anim``, under the name ``clip``."""
    from poseydon.judge import judge_clip

    judges = {kind: one for kind, one in judges.items() if one.unmeasured(rig) is None}
    results = judge_clip(anim, rig, judges.values(), source=source)
    return [{"clip": clip, "judge": kind, "value": value, "threshold": one.threshold, "pass": passed}
            for kind, (one, value, passed) in zip(judges, results, strict=True)]


def _unmeasured(clip: str, rig, judges: Mapping) -> list[dict]:
    """One record for each of ``judges`` that has nothing to measure on ``rig``, under the name ``clip``."""
    reasons = {kind: one.unmeasured(rig) for kind, one in judges.items()}
    return [{"clip": clip, "judge": kind, "reason": reason} for kind, reason in reasons.items() if reason is not None]


def _read_motion(path: Path):
    """The animation in a ``.bvh`` or ``.npz`` file; `ValueError` naming the file when it holds none."""
    import pickle
    import zipfile
    import zlib

    from poseydon.core.animation import Animation
    from poseydon.io.bvh import BVH, BvhParseError

    try:
        return BVH.read(path).to_animation() if path.suffix.lower() == ".bvh" else Animation.load(path)
    except (BvhParseError, LookupError, TypeError, ValueError, EOFError, zipfile.BadZipFile, pickle.UnpicklingError,
            zlib.error) as error:
        raise ValueError(f"{path} does not hold a motion: {error}") from error


def _rig_of(path: Path, rigs: list[str]) -> str:
    """The rig a clip's place names, among ``rigs``, longest name first: ``...__to__<rig>``
    (``retarget``), else ``<rig>__...`` (`sample`), else the clip's folder (a corpus clip). The longest name wins."""
    import re

    from poseydon.ops.retarget_run import SEPARATOR

    stem = re.sub(r"(\.anim)?\.npz$|\.bvh$", "", path.name, flags=re.IGNORECASE)
    for name in rigs:
        if stem.endswith(f"{SEPARATOR}{name}"):
            return name
    for name in rigs:
        if stem.startswith(f"{name}__"):
            return name
    if path.absolute().parent.name in rigs:
        return path.absolute().parent.name
    raise ValueError(f"{path}: the file names no rig of the corpus; pass `rig` (`--rig`)")


def _checkpoint_recipe(config, checkpoint: str | Path | None):
    """A checkpoint's weights and the recipe it was trained under.

    Sampling and retargeting read their config from a yaml that knows nothing about the checkpoint, so a
    `features:` disagreeing with the one it was trained under would otherwise produce the right shapes with
    the wrong meaning. Raises ValueError when the recorded recipe and the config in force disagree; returns
    `(None, None)` when no checkpoint was given at all.
    """
    import torch

    from poseydon.training.recipe import check_recipe, recipe_from_checkpoint

    if not checkpoint:
        print("no checkpoint given: sampling from an untrained model", file=sys.stderr)
        return None, None

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    recorded = recipe_from_checkpoint(state, checkpoint)
    if recorded is None:
        print(
            f"{checkpoint} carries no recipe and none sits beside it: "
            "cannot verify it against this config",
            file=sys.stderr,
        )
    else:
        check_recipe(config, recorded)
    return state, recorded


def _load_weights(model, state) -> None:
    """The denoiser's own parameters, out of a Lightning checkpoint."""
    model.load_state_dict(
        {k.removeprefix("task.model."): v
         for k, v in state.get("state_dict", state).items()
         if k.startswith("task.model.")}
    )
