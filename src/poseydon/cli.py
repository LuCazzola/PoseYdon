"""poseydon command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from poseydon.ingest.pipeline import ingest_corpus

CONFIG_DIR_HELP = "default: the working folder's configs/, else the installed package's copy"
CONFIG_HELP = (
    "any other `--key value` changes the config (`poseydon.config`): `--data unimate` "
    "swaps in configs/data/unimate.yaml, `--model.type anytop` switches the model, "
    "`--data.loader.batch_size 32` sets one value"
)


def _ingest(args: argparse.Namespace) -> int:
    paths = sorted(Path(args.bvh_dir).rglob("*.bvh"))
    if not paths:
        print(f"no .bvh files found under {args.bvh_dir}", file=sys.stderr)
        return 1

    skeleton_of = (lambda _p: args.skeleton) if args.skeleton else None
    result = ingest_corpus(
        paths, args.manifests, args.out, split=args.split, skeleton_of=skeleton_of
    )
    index_path = Path(args.out) / "index.jsonl"
    result.index.save(index_path)

    print(f"ingested {len(result.index)} clips -> {index_path}")
    for path, reason in result.skipped:
        print(f"  skipped {path.name}: {reason}", file=sys.stderr)
    return 0 if result.index.records else 1


def _config(schema, args: argparse.Namespace):
    from draccus.utils import DecodingError, ParsingError

    from poseydon.config import CONFIGS, load

    try:
        return load(schema, args.config_name, args.overrides, Path(args.config_dir or CONFIGS))
    except (DecodingError, ParsingError, ValueError, FileNotFoundError) as error:
        raise SystemExit(f"poseydon {args.command}: {error}") from None


def _prepare(args: argparse.Namespace) -> int:
    from poseydon.build.run import prepare
    from poseydon.config import CorpusConfig

    clips, build = prepare(_config(CorpusConfig, args), args.rigs)
    print(f"\nstage 1: {clips.clips} clips across {len(clips.rigs)} rigs; "
          f"stage 2: {build.clips} clips across {build.rigs} rigs")
    for warning in clips.warnings + build.warnings:
        print(f"  warning: {warning}", file=sys.stderr)
    for failure in build.failures:
        print(f"  FAILED: {failure}", file=sys.stderr)
    if not build.clips:
        print("no clips written", file=sys.stderr)
    return 1 if build.failures or not build.clips else 0


def _train(args: argparse.Namespace) -> int:
    import lightning as L

    from poseydon.config import TrainConfig, to_yaml
    from poseydon.training.build import (
        build_callbacks,
        build_datamodule,
        build_logger,
        build_module,
        build_validation,
        run_name,
    )
    from poseydon.training.recipe import write_recipe

    config = _config(TrainConfig, args)
    if args.print_config:
        print(to_yaml(config))
        return 0

    # `--out` is a directory OF runs, each holding its recipe, checkpoints and logs and named from the config, not the
    # clock, so a resume lands back in it. A fresh run must not: it would overwrite the finished one's recipe and
    # retargets, whatever `max_steps` it runs for.
    run_dir = Path(args.out) / run_name(config)
    if args.resume is None and any((run_dir / "checkpoints").glob("*.ckpt")):
        raise SystemExit(f"{run_dir} holds a trained run: pass --resume, or another --out")

    L.seed_everything(config.seed, workers=True)
    data = build_datamodule(config)
    module = build_module(config, feature_dim=data.train_dataset.spec.dim)

    # What this run was trained with, beside the checkpoints it writes. The
    # module carries the same mapping into every checkpoint's hyperparameters,
    # so a checkpoint moved away from its run directory stays self-describing.
    print(f"wrote {write_recipe(config, run_dir)}")

    logger = build_logger(config, run_dir)
    # Retargeting is the task; training loss does not measure it. Reads the
    # TRAIN dataset because the three pairs are fixed clips, not a split.
    validation = build_validation(config, run_dir, data.train_dataset)
    trainer = L.Trainer(
        max_steps=config.trainer.max_steps,
        accelerator=config.trainer.accelerator,
        devices=config.trainer.devices,
        precision=config.trainer.precision,
        log_every_n_steps=config.trainer.log_every_n_steps,
        gradient_clip_val=config.trainer.gradient_clip_val,
        default_root_dir=str(run_dir),
        # Built once and shared: `build_callbacks` needs to know whether a
        # logger exists, because LearningRateMonitor cannot run without one.
        callbacks=build_callbacks(run_dir, logger, validation),
        # None means no `WANDB_API_KEY`; `False` is how Lightning is told to
        # log nowhere at all, rather than to fall back to its own default.
        logger=logger or False,
        enable_progress_bar=not args.quiet,
        # A corpus with no validation split should not have one invented for it.
        limit_val_batches=1.0 if data.has_validation else 0,
        num_sanity_val_steps=2 if data.has_validation else 0,
    )
    trainer.fit(module, datamodule=data, ckpt_path=args.resume)
    return 0


def _checkpoint_recipe(config, checkpoint: str | None, verb: str):
    """A checkpoint's weights and the recipe it was trained under.

    Both `sample` and `retarget` read their config from a yaml that knows
    nothing about the checkpoint, so a `features:` disagreeing with the one it
    was trained under would otherwise produce the right shapes with the wrong
    meaning. Raises ValueError when the recorded recipe and the config in force
    disagree; returns `(None, None)` when no checkpoint was given at all.
    """
    import torch

    from poseydon.training.recipe import check_recipe, recipe_from_checkpoint

    if not checkpoint:
        print(f"no --checkpoint given: {verb} from an untrained model", file=sys.stderr)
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


def _sample(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from poseydon.config import SampleConfig
    from poseydon.core.batch import Cond, Masks
    from poseydon.data.collate import collate
    from poseydon.features import reconstruct
    from poseydon.io.bvh import BVH
    from poseydon.ops.base import OPERATIONS
    from poseydon.ops.retarget_run import _whole_clip, find_clip_of_rig
    from poseydon.sampling.base import SAMPLERS
    from poseydon.training.build import build_dataset, build_model, build_process

    config = _config(SampleConfig, args)
    torch.manual_seed(config.seed)

    # Before anything is built: this config is read from `configs/sample.yaml`
    # and knows nothing about the checkpoint, so a `features:` that disagrees
    # with the one it was trained under would otherwise sample silent garbage.
    try:
        state, _recorded = _checkpoint_recipe(config, args.checkpoint, "sampling")
    except ValueError as mismatch:
        print(mismatch, file=sys.stderr)
        return 1

    dataset = build_dataset(config)
    skeleton = config.skeleton or dataset.records[0].skeleton
    try:
        record = find_clip_of_rig(dataset, skeleton)
    except LookupError as missing:
        print(missing, file=sys.stderr)
        return 1

    # The rest clip supplies the skeleton's conditioning and geometry; see
    # `find_clip_of_rig` for why no other clip will do.
    template = collate([_whole_clip(dataset, record)])
    process = build_process(config)
    model = build_model(config, feature_dim=template.spec.dim).eval()

    if state is not None:
        _load_weights(model, state)

    n, frames = config.n_samples, config.n_frames
    joints = template.n_joints
    cond = Cond({k: _tile(v, n) for k, v in template.cond.payloads.items()})
    masks = Masks(
        frames=torch.ones(n, frames, dtype=torch.bool),
        joints=template.masks.joints[:1].repeat(n, 1),
    )

    sampler = SAMPLERS.build(config.sampler)
    operation = OPERATIONS.build(config.operation)
    with torch.no_grad():
        out = operation.run(
            model=model,
            process=process,
            sampler=sampler,
            shape=(n, joints, template.spec.dim, frames),
            cond=cond,
            masks=masks,
        )

    normalizer = dataset._normalizer(skeleton, template.spec)
    reference = dataset._anim(record)

    method = config.reconstruct.type
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        features = normalizer.denormalize(out[i].permute(2, 0, 1).cpu().numpy().astype("float64"))
        positions, anim = reconstruct(config.reconstruct, features, template.spec, reference)

        stem = out_dir / f"{skeleton}__sample_{i:03d}"
        np.save(f"{stem}.positions.npy", positions)
        if anim is None:
            print(f"wrote {stem}.positions.npy  (`{method}` yields no rotations, so no BVH)")
        else:
            # The animation exactly as generated (the BVH rounds to 6
            # decimals and has no channels for a joint the reduction left as
            # a leaf).
            anim.save(f"{stem}.anim.npz")
            BVH.from_animation(anim).write(f"{stem}.bvh")
            print(f"wrote {stem}.anim.npz, {stem}.bvh  (reconstruct={method})")

        if args.render:
            from poseydon.io.render import render_skeleton

            render_skeleton(
                f"{stem}.mp4", reference.parents, positions,
                fps=round(reference.fps), title=f"{skeleton}  ({method})", zoom=args.zoom,
            )
            print(f"wrote {stem}.mp4")
    return 0


def _retarget(args: argparse.Namespace) -> int:
    import torch

    from poseydon.config import SampleConfig
    from poseydon.ops.retarget_run import run_retarget
    from poseydon.sampling.diffusion import DDPM
    from poseydon.training.build import build_dataset, build_model, build_process
    from poseydon.training.recipe import DEFAULT_RECONSTRUCT

    # AnyTop, `configs/sample.yaml`'s default model, has no semantic encoder and `Retarget.run` refuses it rather than
    # return unconditional motion, so this verb defaults to a model that can; an explicit `--model ...` still wins.
    if not any(o == "--model" or o.startswith(("--model.", "--model=")) for o in args.overrides):
        args.overrides = ["--model", "modiffae", *args.overrides]

    config = _config(SampleConfig, args)
    torch.manual_seed(config.seed)

    try:
        state, recorded = _checkpoint_recipe(config, args.checkpoint, "retargeting")
    except ValueError as mismatch:
        print(mismatch, file=sys.stderr)
        return 1

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(config)
    model = build_model(config, feature_dim=dataset.spec.dim).eval().to(device)
    if state is not None:
        _load_weights(model, state)

    # The recipe, not this verb, says how a generated tensor becomes a skeleton: `sample`, `retarget` and validation
    # read the same recorded choice, so they cannot disagree on what the checkpoint's output means. `None` lets
    # `run_retarget` fall back to the recipe module's default.
    method = str(recorded["reconstruct"]) if recorded and "reconstruct" in recorded else None
    if method is None and recorded is not None:
        print(
            f"{args.checkpoint}'s recipe records no reconstruction; "
            f"falling back to `{DEFAULT_RECONSTRUCT}`",
            file=sys.stderr,
        )

    try:
        result = run_retarget(
            model=model,
            process=build_process(config),
            # DDPM: retargeting has no transition zone to anchor, so DDIM
            # inversion buys nothing.
            sampler=DDPM(),
            dataset=dataset,
            content=args.content,
            target_rig=args.target,
            out_dir=args.out,
            device=device,
            generator=torch.Generator(device=device).manual_seed(config.seed),
            reconstruct=method,
            guidance_scale=args.guidance_scale,
        )
    except (LookupError, ValueError) as failure:
        print(failure, file=sys.stderr)
        return 1

    for path in result.paths:
        print(f"wrote {path}")
    print(
        f"  {result.solved_positions.shape[0]} frames on {args.target}, "
        f"{result.solved_positions.shape[1]} joints, reconstruct={result.reconstruct}"
    )
    return 0


def _tile(value, times: int):
    """Repeat one skeleton's conditioning across a batch of samples."""
    if isinstance(value, dict):
        return {k: _tile(v, times) for k, v in value.items()}
    return value[:1].repeat(times, *([1] * (value.ndim - 1)))


def _export(args: argparse.Namespace) -> int:
    from poseydon.core.animation import Animation
    from poseydon.export import RigRecord
    from poseydon.io.bvh import BVH
    path = Path(args.input)
    # A `.anim.npz` (what `sample`/`retarget` write beside the BVH) is the
    # animation exactly as saved; a BVH has no rotation for a leaf joint.
    anim = BVH.read(path).to_animation() if path.suffix.lower() == ".bvh" else Animation.load(path)
    if args.bare_skeleton:
        # An FBX or GLB always carries the rig's mesh, so there is no bare one.
        if args.format != "bvh":
            print("--bare-skeleton writes BVH only", file=sys.stderr)
            return 2
        BVH.from_animation(anim).write(args.out)
        print(f"wrote {args.out}")
        return 0
    record = RigRecord.load(args.corpus, args.rig, layout=args.layout)
    if path.suffix.lower() == ".bvh" and tuple(anim.names) == record._model_names:
        print(
            "warning: a model-view BVH has no rotation for its leaves (Dog's ears, "
            "tail tip), so they export at rest; pass the `.anim.npz` beside it instead",
            file=sys.stderr,
        )
    try:
        if args.format in ("fbx", "glb"):
            asset = record.asset
            if asset.suffix.lower() != f".{args.format}":
                print(f"{args.rig}'s rest asset is {asset.name}: export it with --format {asset.suffix[1:].lower()} "
                      "(there is no FBX/GLB conversion)", file=sys.stderr)
                return 2
            # The asset is in source space; a prepared clip is placed in canonical space.
            space = None
            if args.representation == "source":
                anim = record.restore(anim, facing_from=args.facing_from)
            else:
                anim, space = record.placement(anim, facing_from=args.facing_from)
            if args.format == "glb":
                from poseydon.io.gltf import GLB
                GLB.from_animation(anim, asset, space, record.fixed).write(args.out)
            else:
                from poseydon.io.fbx import FBX
                FBX.from_animation(anim, asset, space, record.fixed).write(args.out, embed_textures=True)
        else:
            if args.representation == "source":
                anim = record.restore(anim, facing_from=args.facing_from)
            channels = record.source_channels if args.representation == "source" else None
            BVH.from_animation(anim, channels=channels).write(args.out)
    except (LookupError, ValueError, RuntimeError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"wrote {args.out}")
    return 0

def registries() -> dict:
    """Every registry the library defines, under the name `poseydon list` prints it by."""
    from poseydon.augment import AUGMENTATIONS
    from poseydon.build.clips import CLIP_OPS
    from poseydon.build.corpus import CORPORA
    from poseydon.build.names import JOINT_NAMES
    from poseydon.build.prepare import PREPARE
    from poseydon.build.sources import SOURCES
    from poseydon.conditioners import CONDITIONERS
    from poseydon.data.window import WINDOWS
    from poseydon.features import FEATURES
    from poseydon.features.reconstruct import RECONSTRUCTORS
    from poseydon.features.reduce import REDUCE
    from poseydon.losses import LOSSES
    from poseydon.models import MODELS
    from poseydon.ops import OPERATIONS
    from poseydon.process import PROCESSES
    from poseydon.sampling import CONTROLS, SAMPLERS
    from poseydon.sampling.controls.latent_mix import SCHEDULES
    from poseydon.solvers import IK_TERMS, SOLVERS

    return {
        "sources": SOURCES,
        "clips": CLIP_OPS,
        "prepare": PREPARE,
        "reduce": REDUCE,
        "corpora": CORPORA,
        "joint_names": JOINT_NAMES,
        "features": FEATURES,
        "conditioners": CONDITIONERS,
        "augmentations": AUGMENTATIONS,
        "losses": LOSSES,
        "models": MODELS,
        "processes": PROCESSES,
        "samplers": SAMPLERS,
        "controls": CONTROLS,
        "operations": OPERATIONS,
        "windows": WINDOWS,
        "reconstructors": RECONSTRUCTORS,
        "ik_terms": IK_TERMS,
        "solvers": SOLVERS,
        "schedules": SCHEDULES,
    }


def _list(args: argparse.Namespace) -> int:
    kinds = registries()
    if args.kind is not None and args.kind not in kinds:
        print(f"unknown kind {args.kind!r}; known kinds: {', '.join(kinds)}", file=sys.stderr)
        return 2
    for kind, registry in kinds.items():
        if args.kind in (None, kind):
            print(f"{kind}:")
            for name in registry.names():
                print(f"  {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="poseydon", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="align a BVH corpus and build its index")
    ingest.add_argument("bvh_dir", help="directory of source .bvh files")
    ingest.add_argument("--manifests", required=True, help="directory of skeleton manifests")
    ingest.add_argument("--out", required=True, help="output directory")
    ingest.add_argument("--split", default="train")
    ingest.add_argument(
        "--skeleton",
        default=None,
        help="force every file to this skeleton, for a flat directory of one character",
    )
    ingest.set_defaults(func=_ingest)

    prepare = sub.add_parser(
        "prepare", help="build a corpus from its raw files: prepared clips, features, stats and index",
        epilog=CONFIG_HELP, allow_abbrev=False,
    )
    prepare.add_argument("--config-dir", default=None, help=CONFIG_DIR_HELP)
    prepare.add_argument("--config-name", default="build")
    prepare.add_argument("--rigs", nargs="*", default=None, help="default: every rig under the dataset's paths.rigs")
    prepare.set_defaults(func=_prepare)

    train = sub.add_parser("train", help="train a model", epilog=CONFIG_HELP, allow_abbrev=False)
    train.add_argument("--config-dir", default=None, help=CONFIG_DIR_HELP)
    train.add_argument("--config-name", default="train")
    train.add_argument("--out", default="runs", help="directory of runs; this run gets one inside")
    train.add_argument(
        "--resume", default=None, help="checkpoint to continue from, e.g. <run>/checkpoints/last.ckpt"
    )
    train.add_argument("--print-config", action="store_true", help="show the config and exit")
    train.add_argument("--quiet", action="store_true")
    train.set_defaults(func=_train)

    sample = sub.add_parser(
        "sample", help="generate motion and write BVH", epilog=CONFIG_HELP, allow_abbrev=False
    )
    sample.add_argument("--config-dir", default=None, help=CONFIG_DIR_HELP)
    sample.add_argument("--config-name", default="sample")
    sample.add_argument("--checkpoint", default=None)
    sample.add_argument("--out", default="samples")
    sample.add_argument("--render", action="store_true", help="also write an MP4 per sample")
    sample.add_argument(
        "--zoom", type=float, default=1.0, help="render framing; >1 moves the camera closer"
    )
    sample.set_defaults(func=_sample)

    retarget = sub.add_parser(
        "retarget", help="carry one clip's motion onto another rig and write BVH",
        epilog=CONFIG_HELP, allow_abbrev=False,
    )
    retarget.add_argument("--config-dir", default=None, help=CONFIG_DIR_HELP)
    retarget.add_argument("--config-name", default="sample")
    retarget.add_argument("--checkpoint", default=None)
    retarget.add_argument(
        "--content", required=True, help="the clip to take motion FROM, as `<rig>/<action>`"
    )
    retarget.add_argument("--target", required=True, help="the rig to decode onto")
    retarget.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="classifier-free guidance strength: 1.0 (the default) is the model "
        "as trained, 0.0 is the unconditional branch, above 1.0 extrapolates. "
        "Anything but 1.0 needs a checkpoint trained with --model.cond_drop > 0, "
        "and costs a second forward pass per step",
    )
    retarget.add_argument("--out", default="retargets", help="directory for the three files")
    retarget.add_argument(
        "--device", default=None, help="cpu or cuda; defaults to cuda when one is visible"
    )
    retarget.set_defaults(func=_retarget)

    export = sub.add_parser("export", help="export prepared or original motion")
    export.add_argument("input")
    export.add_argument("--corpus", required=True, help="the prepared corpus the rig is in (a data config's paths.root)")
    export.add_argument("--rig", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--representation", choices=("prepared", "source"), default="prepared")
    export.add_argument("--format", choices=("bvh", "fbx", "glb"), default="bvh",
                        help="fbx or glb: the rig's own mesh format, its rest asset's")
    export.add_argument("--facing-from", default=None)
    export.add_argument(
        "--layout",
        choices=("rot6d_joint", "rot6d_bone"),
        default="rot6d_joint",
        help="the rotation block the model was trained with; it decides which joints its output has",
    )
    export.add_argument(
        "--bare-skeleton",
        action="store_true",
        help="write the input animation as a BVH skeleton, without a rig",
    )
    export.set_defaults(func=_export)

    listing = sub.add_parser("list", help="show the components available by name")
    listing.add_argument("kind", nargs="?", default=None)
    listing.set_defaults(func=_list)

    args, rest = parser.parse_known_args(argv)
    if args.command in ("prepare", "train", "sample", "retarget"):
        args.overrides = rest
    elif rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
