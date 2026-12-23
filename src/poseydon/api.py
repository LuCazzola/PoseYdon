"""The quickstart as Python: `prepare`, `train`, `sample` and `export`, the work behind the commands of those names.

Each takes the config its command loads (`poseydon.config.load` with the same ``--key value`` overrides), so::

    from poseydon.api import export, prepare, sample, train
    from poseydon.config import CorpusConfig, SampleConfig, TrainConfig, load

    prepare(load(CorpusConfig, "build", ["--data", "truebones"]))
    run = train(load(TrainConfig, "train", ["--data", "truebones"]))
    clips = sample(load(SampleConfig, "sample", ["--data", "truebones"]), checkpoint=run / "checkpoints" / "last.ckpt")
    export(clips[0], corpus="data/truebones", rig="Dog", out="dog.bvh", representation="source")

`judge` takes the files `sample` and `export` write, and no config; `calibrate` measures its thresholds on a corpus.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from poseydon.build.run import prepare

__all__ = ["calibrate", "export", "judge", "prepare", "sample", "train"]


def train(config, out: str | Path = "runs", resume: str | Path | None = None, progress_bar: bool = True) -> Path:
    """Train under a decoded `poseydon.config.TrainConfig`; returns the run's directory inside ``out``.

    The run directory is named from the config, not the clock, so a resume lands back in it; a fresh run
    into one that holds checkpoints raises `FileExistsError` rather than overwrite its recipe.
    """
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
    import numpy as np
    import torch

    from poseydon.core.batch import Cond, Masks
    from poseydon.data.collate import collate
    from poseydon.features import reconstruct
    from poseydon.io.bvh import BVH
    from poseydon.ops.base import OPERATIONS
    from poseydon.ops.retarget_run import _resolve, _whole_clip, find_clip_of_rig
    from poseydon.sampling.base import SAMPLERS
    from poseydon.core.registry import entry_of
    from poseydon.training.build import build_dataset, build_model, build_process
    from poseydon.training.recipe import reconstruct_of

    torch.manual_seed(config.seed)
    # Before anything is built: the config knows nothing of the checkpoint, so a `features:` that disagrees
    # with the one it was trained under would otherwise sample silent garbage.
    state, recorded = _checkpoint_recipe(config, checkpoint, "sampling")

    dataset = build_dataset(config)
    n, frames = config.n_samples, config.n_frames
    operation = OPERATIONS.build(config.operation)
    if config.skeleton and operation.rig and config.skeleton != operation.rig:
        raise ValueError(f"the operation samples on {operation.rig} and `skeleton` asks for {config.skeleton}")
    operation.bind(lambda clip: collate([_whole_clip(dataset, _resolve(dataset, clip))] * n))
    skeleton = operation.rig or config.skeleton or dataset.records[0].skeleton
    record = find_clip_of_rig(dataset, skeleton)

    # The rest clip supplies the skeleton's conditioning and geometry; see `find_clip_of_rig` for why.
    template = collate([_whole_clip(dataset, record)])
    process = build_process(config)
    model = build_model(config, feature_dim=template.spec.dim).eval()
    if state is not None:
        _load_weights(model, state)

    cond = Cond({k: _tile(v, n) for k, v in template.cond.payloads.items()})
    masks = Masks(
        frames=torch.ones(n, frames, dtype=torch.bool),
        joints=template.masks.joints[:1].repeat(n, 1),
    )
    with torch.no_grad():
        generated = operation.run(
            model=model,
            process=process,
            sampler=SAMPLERS.build(config.sampler),
            shape=(n, template.n_joints, template.spec.dim, frames),
            cond=cond,
            masks=masks,
        )

    normalizer = dataset._normalizer(skeleton, template.spec)
    reference = dataset._anim(record)
    chosen = reconstruct_of(config.reconstruct, recorded)
    method = entry_of(chosen)["type"]
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i in range(n):
        features = normalizer.denormalize(generated[i].permute(2, 0, 1).cpu().numpy().astype("float64"))
        positions, anim = reconstruct(chosen, features, template.spec, reference)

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
            GLB.from_animation(anim, asset, space, record.fixed).write(out)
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
) -> list[dict]:
    """Every registered judge's verdict on each of ``clips`` (``.npz`` or BVH), with no reference clip.

    Returns one ``{"clip", "judge", "value", "threshold", "pass"}`` per clip and judge, clips in the order given and
    judges by name (`poseydon.judge.JUDGES`). A clip that is not finite has the value None and does not pass.

    ``rig`` is the clips' rig in the prepared ``corpus``; without it, each file's name gives it (``<rig>__...`` from
    `sample`, ``...__to__<rig>`` from ``retarget``), else its folder's. ``representation`` is the space the clips stand
    in, ``"prepared"`` or ``"source"``; without it, an ``.npz`` is prepared and a BVH is found out from its joints and
    size. ``layout`` and ``rigs_dir`` are `export`'s. ``thresholds`` is a file `calibrate` wrote, or what it returned; a
    judge it does not name, and every judge without it, keeps its own threshold. Raises `ValueError` for a file that
    cannot be judged, with no verdict on the others: a list with a hole would read as a pass.
    """
    from poseydon.judge import JUDGES, judge_clip, read_thresholds, stands_in_source
    from poseydon.rig import Rig

    if representation not in (None, "prepared", "source"):
        raise ValueError(f"representation is `prepared` or `source`, not {representation!r}")
    if isinstance(clips, (str, Path)):
        clips = [clips]
    folder = Path(rigs_dir) if rigs_dir is not None else Path(corpus) / "rigs"
    given = {} if thresholds is None else read_thresholds(thresholds)
    judges = {name: JUDGES.get(name)(threshold=given[name]) if name in given else JUDGES.build(name)
              for name in JUDGES.names()}
    rigs: dict[str, Rig] = {}
    if rig is None:
        known = sorted((m.parent.name for m in folder.glob("*/manifest.yaml")), key=len, reverse=True)
    verdicts = []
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
            results = judge_clip(anim, rigs[name], judges.values(), source=source)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        verdicts += [
            {"clip": str(path), "judge": kind, "value": value, "threshold": one.threshold, "pass": passed}
            for kind, (one, value, passed) in zip(judges, results)
        ]
    return verdicts


def calibrate(corpus: str | Path, *, layout: str = "rot6d_joint", rigs_dir: str | Path | None = None) -> dict:
    """Every registered judge's threshold, measured on the clips of the prepared ``corpus``.

    Returns ``{"date", "percentile", "judges": {name: entry}}``, each entry `poseydon.judge.calibrate`'s; `judge`
    takes it as ``thresholds``. Every indexed clip counts, those a data config leaves out of training (``filter:``) too.
    A clip that is not finite is left out, and the entry's ``clips`` shows it. ``layout`` and ``rigs_dir`` are
    `export`'s. Raises `ValueError` for an index with no clip and for a clip that cannot be judged.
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
    # One rig at a time, so only one is in memory.
    for name, clips in rigs.items():
        for verdict in judge(clips, corpus, name, representation="prepared", layout=layout, rigs_dir=rigs_dir):
            values[verdict["judge"]].append(verdict["value"])
    entries = {}
    for name, measured in values.items():
        try:
            entries[name] = calibrate_judge(JUDGES.build(name), measured)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return {"date": date.today().isoformat(), "percentile": PERCENTILE, "judges": entries}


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


def _checkpoint_recipe(config, checkpoint: str | Path | None, verb: str):
    """A checkpoint's weights and the recipe it was trained under.

    Sampling and retargeting read their config from a yaml that knows nothing about the checkpoint, so a
    `features:` disagreeing with the one it was trained under would otherwise produce the right shapes with
    the wrong meaning. Raises ValueError when the recorded recipe and the config in force disagree; returns
    `(None, None)` when no checkpoint was given at all.
    """
    import torch

    from poseydon.training.recipe import check_recipe, recipe_from_checkpoint

    if not checkpoint:
        print(f"no checkpoint given: {verb} from an untrained model", file=sys.stderr)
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


def _tile(value, times: int):
    """Repeat one skeleton's conditioning across a batch of samples."""
    if isinstance(value, dict):
        return {k: _tile(v, times) for k, v in value.items()}
    return value[:1].repeat(times, *([1] * (value.ndim - 1)))
