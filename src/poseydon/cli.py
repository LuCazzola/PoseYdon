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
    from poseydon.api import prepare
    from poseydon.build.run import NoCharacterError
    from poseydon.config import CorpusConfig

    try:
        clips, build = prepare(_config(CorpusConfig, args), args.rigs)
    except NoCharacterError as error:
        raise SystemExit(f"poseydon prepare: {error}") from None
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
    from poseydon.api import train
    from poseydon.config import TrainConfig, to_yaml

    config = _config(TrainConfig, args)
    if args.print_config:
        print(to_yaml(config))
        return 0
    try:
        train(config, out=args.out, resume=args.resume, progress_bar=not args.quiet)
    except FileExistsError as trained:
        raise SystemExit(f"{trained} (pass --resume, or another --out)") from None
    return 0


def _sample(args: argparse.Namespace) -> int:
    from poseydon.api import sample
    from poseydon.config import SampleConfig

    try:
        sample(_config(SampleConfig, args), checkpoint=args.checkpoint, out=args.out, render=args.render, zoom=args.zoom)
    except KeyError:
        # a missing key inside generation is a bug to trace, not a skeleton the corpus lacks
        raise
    except (LookupError, ValueError) as failure:
        print(failure, file=sys.stderr)
        return 1
    return 0


def _retarget(args: argparse.Namespace) -> int:
    import functools

    import torch

    from poseydon.config import SampleConfig
    from poseydon.ops.retarget_run import write_retarget
    from poseydon.pipeline import MotionPipeline
    from poseydon.training.build import build_dataset

    # AnyTop, `configs/sample.yaml`'s default model, has no semantic encoder and `Retarget.run` refuses it rather than
    # return unconditional motion, so this verb defaults to a model that can; an explicit `--model ...` still wins.
    if not any(o == "--model" or o.startswith(("--model.", "--model=")) for o in args.overrides):
        args.overrides = ["--model", "modiffae", *args.overrides]

    config = _config(SampleConfig, args)
    torch.manual_seed(config.seed)

    try:
        # DDPM: retargeting has no transition zone to anchor, so DDIM
        # inversion buys nothing.
        pipe = MotionPipeline.from_config(config, args.checkpoint, sampler="ddpm")
    except ValueError as mismatch:
        print(mismatch, file=sys.stderr)
        return 1

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe.model.to(device)
    dataset = build_dataset(config)

    try:
        generator = torch.Generator(device=device).manual_seed(config.seed)
        result = write_retarget(
            functools.partial(pipe.run, seed=config.seed, generator=generator),
            pipe.reconstruct, dataset, args.content, args.target, args.out, args.guidance_scale,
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


def _export(args: argparse.Namespace) -> int:
    from poseydon.api import export
    from poseydon.core.registry import import_custom

    import_custom(args.custom_imports)
    try:
        out = export(args.input, args.corpus, args.rig, args.out, representation=args.representation,
                     format=args.format, facing_from=args.facing_from, layout=args.layout,
                     bare_skeleton=args.bare_skeleton, rigs_dir=args.rigs_dir)
    except (LookupError, ValueError, RuntimeError, OSError, ImportError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


def _judge_refusal(args: argparse.Namespace) -> str | None:
    """Why `judge`'s arguments cannot go together, or None."""
    if args.calibrate:
        given = {"clips": args.clips, "--rig": args.rig, "--representation": args.representation,
                 "--thresholds": args.thresholds, "--checkpoint": args.checkpoint is not None,
                 "--n-samples": args.n_samples is not None}
        extra = [name for name, value in given.items() if value]
        if extra:
            return f"--calibrate measures every clip of the corpus and takes no {', '.join(extra)}"
        return None
    if args.checkpoint is not None:
        given = {"clips": args.clips, "--representation": args.representation}
        extra = [name for name, value in given.items() if value]
        if extra:
            return f"--checkpoint judges the clips it generates and takes no {', '.join(extra)}"
        if not args.checkpoint or not Path(args.checkpoint).exists():
            return f"--checkpoint: no such file or folder: {args.checkpoint}"
        return None
    if args.n_samples is not None:
        return "--n-samples counts the clips to generate: it needs --checkpoint"
    if not args.clips:
        return "no clip to judge: name clips, or pass --checkpoint or --calibrate"
    if args.rig and len(args.rig) > 1:
        return "--rig is given once for clip files; more than once only with --checkpoint"
    return None


def _verdict_lines(verdicts: list[dict]) -> str:
    import json

    return "".join(json.dumps(v) + "\n" for v in verdicts)


def _count_lines(verdicts: list[dict], not_judged: list[dict]) -> list[str]:
    from poseydon.api import counts

    lines = []
    for judge, n in counts(verdicts, not_judged).items():
        line = f"{judge}: {n['clips']} clips, {n['passed']} passed, {n['failed']} failed"
        if n["not_judged"]:
            reasons = dict.fromkeys(record["reason"] for record in not_judged if record["judge"] == judge)
            line += f", {n['not_judged']} not judged: {'; '.join(reasons)}"
        lines.append(line)
    return lines


def _write(lines: str, out: str | Path | None) -> None:
    """``lines`` into the file ``out``, or onto standard output."""
    if out is None:
        sys.stdout.write(lines)
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(lines, encoding="utf-8")


def _judge_checkpoint(args: argparse.Namespace) -> int:
    """`poseydon judge --checkpoint`: verdicts on standard output, all else on standard error; all of it in `--out`."""
    from poseydon.api import judge_checkpoint, newest_checkpoint

    checkpoint = Path(args.checkpoint)
    if checkpoint.is_dir():
        checkpoint = newest_checkpoint(checkpoint)
        if checkpoint is None:
            print(f"no checkpoint under {args.checkpoint}", file=sys.stderr)
            return 0
    out = None if args.out is None else Path(args.out)
    if out is not None and out.exists() and not (out.is_dir() and not any(out.iterdir())):
        print(f"{args.out} is not an empty folder: name a new one, so no older clip or verdict is read as this run's",
              file=sys.stderr)
        return 2
    head = f"checkpoint: {checkpoint}"
    print(head, file=sys.stderr, flush=True)
    result = judge_checkpoint(
        checkpoint, args.corpus, args.rig, n_samples=2 if args.n_samples is None else args.n_samples,
        rigs_dir=args.rigs_dir, thresholds=args.thresholds, out=out,
    )
    verdicts = result["verdicts"]
    report = [f"skipped {rig}: {' '.join(reason.splitlines())}" for rig, reason in result["skipped"].items()]
    report += _count_lines(verdicts, result["not_judged"])
    if out is None:
        _write(_verdict_lines(verdicts), None)
    else:
        _write(_verdict_lines(verdicts), out / "verdicts.jsonl")
        _write("".join(f"{line}\n" for line in [head, *report]), out / "counts.txt")
    for line in report:
        print(line, file=sys.stderr)
    return 0 if all(v["pass"] for v in verdicts) else 1


def _judge(args: argparse.Namespace) -> int:
    import yaml

    from poseydon.api import calibrate, judge
    from poseydon.core.registry import import_custom
    from poseydon.core.skeleton import ManifestError

    refused = _judge_refusal(args)
    if refused:
        print(refused, file=sys.stderr)
        return 2
    import_custom(args.custom_imports)
    try:
        if args.checkpoint is not None:
            return _judge_checkpoint(args)
        if args.calibrate:
            written = calibrate(args.corpus, layout=args.layout, rigs_dir=args.rigs_dir)
            _write(yaml.safe_dump(written, sort_keys=False), args.out)
            for name, reason in written.get("not_calibrated", {}).items():
                print(f"{name}: not calibrated: {reason}", file=sys.stderr)
            return 0
        not_judged: list[dict] = []
        verdicts = judge(args.clips, args.corpus, args.rig[0] if args.rig else None, layout=args.layout,
                         representation=args.representation, rigs_dir=args.rigs_dir, thresholds=args.thresholds,
                         not_judged=not_judged)
        _write(_verdict_lines(verdicts), args.out)
        for line in _count_lines(verdicts, not_judged):
            print(line, file=sys.stderr)
    except (LookupError, ValueError, OSError, ManifestError) as error:
        # One line: what `torch.load` says of a file that is no checkpoint runs over many.
        print(" ".join(str(error).splitlines()) if args.checkpoint is not None else error, file=sys.stderr)
        return 2
    return 0 if all(v["pass"] for v in verdicts) else 1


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
    from poseydon.judge import JUDGES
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
        "judges": JUDGES,
    }


def _list(args: argparse.Namespace) -> int:
    from poseydon.core.registry import import_custom

    import_custom(args.custom_imports)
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
    export.add_argument("--rigs-dir", default=None,
                        help="the folder of the rig records (a data config's paths.rigs); default <corpus>/rigs")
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
    export.add_argument("--custom_imports", action="append", default=None, metavar="MODULE",
                   help="a module to import first, so the components it registers are known (repeatable)")
    export.set_defaults(func=_export)

    judge = sub.add_parser("judge", help="say whether generated clips are acceptable, with no reference clip: clip "
                                         "files, or clips it makes from a checkpoint; or measure the thresholds on a "
                                         "corpus")
    judge.add_argument("clips", nargs="*", help="`.anim.npz` files of `sample` or `retarget`, or BVH files of `export`")
    judge.add_argument("--corpus", required=True, help="the prepared corpus the rig is in (a data config's paths.root)")
    judge.add_argument("--rigs-dir", default=None,
                       help="the folder of the rig records (a data config's paths.rigs); default <corpus>/rigs")
    judge.add_argument("--rig", action="append", default=None,
                       help="the clips' rig; default: the one each file's name or folder gives. With --checkpoint: a rig "
                            "to generate on, repeatable; default: every rig of the corpus's index, at about 5 seconds "
                            "a clip on a CPU")
    judge.add_argument("--checkpoint", default=None, metavar="PATH",
                       help="a checkpoint, or a folder: the newest one under it. Generate clips with it and judge those")
    judge.add_argument("--n-samples", type=int, default=None, metavar="N",
                       help="with --checkpoint: the clips to generate for each rig; default 2")
    judge.add_argument("--representation", choices=("prepared", "source"), default=None,
                       help="the space the clips stand in, as `export` names it; default: found from each file")
    judge.add_argument(
        "--layout",
        choices=("rot6d_joint", "rot6d_bone"),
        default="rot6d_joint",
        help="the rotation block the model was trained with; it decides which joints its output has; --checkpoint "
             "ignores it",
    )
    judge.add_argument("--calibrate", action="store_true",
                       help="measure every clip of the corpus and write the judges' thresholds as YAML, instead of "
                            "judging clips")
    judge.add_argument("--thresholds", default=None, metavar="FILE",
                       help="a file `--calibrate` wrote; default: each judge's own threshold")
    judge.add_argument("--out", default=None,
                       help="a file for the verdicts, one JSON line each, or for the thresholds; default: standard output. "
                            "With --checkpoint: a folder for the clips, `verdicts.jsonl` and `counts.txt`")
    judge.add_argument("--custom_imports", action="append", default=None, metavar="MODULE",
                   help="a module to import first, so the components it registers are known (repeatable)")
    judge.set_defaults(func=_judge)

    listing = sub.add_parser("list", help="show the components available by name")
    listing.add_argument("kind", nargs="?", default=None)
    listing.set_defaults(func=_list)
    listing.add_argument("--custom_imports", action="append", default=None, metavar="MODULE",
                   help="a module to import first, so the components it registers are known (repeatable)")

    args, rest = parser.parse_known_args(argv)
    if args.command in ("prepare", "train", "sample", "retarget"):
        args.overrides = rest
    elif rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
