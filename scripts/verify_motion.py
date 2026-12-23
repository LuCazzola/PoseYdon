"""Judge the FBX or GLB files the pipeline returns against the user's vendor rig.

    build  --data D --rig R [--clip C] [--smoke] [--all-frames] [--floor] [--out DIR]   write the stage files of a round trip
    file   FILE.fbx|FILE.glb|FILE.bvh (--reference REF | --rig R --data D [--clip C.npz]) [--out DIR]
                                                                              one file with no source: an FBX or a GLB gets C1, C2a, C5, C6 (C5 needs --rig);
                                                                              a BVH gets B1, B2, B4; it also judges (the shell script runs Blender in between)
    judge  DIR                                                                run the checks, write report.json / report.txt

An FBX needs the FBX SDK (`uv sync --group fbx`), a GLB needs nothing; the run directory is `<out>/<Rig>__<clip>/`, `--out` defaults to
`tmp/verify`. Exit status is non-zero unless every check is PASS or ALLOWED
(docs/parallax/pages/user-guide/verification.md).

    uv run scripts/verify_motion.py build --data truebones --rig Camel
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from poseydon.build.corpus import cache_dir
from poseydon.config import load_data
from poseydon.build.sources import SOURCES
from poseydon.core.skeleton import SkeletonManifest
from poseydon.core.animation import RigidBodyAnimation
from poseydon.export import RigRecord
from poseydon.io.bvh import BVH
from poseydon.io.gltf import GLB
from scripts.build_stage_samples import build as build_stages
from tools.verify.case import Case, index_takes, rig_take, commit, load_case, sample_frames, sha256, zero_clip
from tools.verify.bvh import bvh_checks
from tools.verify.checks import ZERO, c1_inventory, c2a_skin, c6_second_reader, c2b_fidelity, c3_canonical, c4_zero, c5_sanity, c5_stability, rig_limits
from tools.verify.checks import C5
from tools.verify.report import Check, Report, Status, apply_allowances, not_applicable
from tools.verify.scene import Take, frame_numbers, is_glb, open_scene, write_scene

CONFIG = Path("configs/verify")
STAGES = ("2_prepared", "3_model", "4_roundtrip")


def write_zero(record: RigRecord, path: Path) -> None:
    """The rig's zero pose (`tools/verify/case.py:zero_clip`) placed in canonical space."""
    placed, space = record.placement(zero_clip(record))
    write_scene(placed, record.asset, path, space, record.fixed)


def _write_case(run: Path, case: Case, extra: dict) -> None:
    named = {"clip_fbx": case.clip_fbx, "skin_fbx": case.skin_fbx, **case.files}
    (run / "case.json").write_text(json.dumps({
        "data": case.data_name, "rig": case.rig, "action": case.action,
        "files": {k: str(v) for k, v in case.files.items()},
        "clip_fbx": str(case.clip_fbx), "skin_fbx": str(case.skin_fbx),
        "clip_animation": case.clip_animation, "skin_animation": case.skin_animation,
        "frames": case.frames.tolist(), "source_frames": case.source_frames.tolist(),
        "window": None if case.window is None else [int(x) for x in case.window], "floor": case.floor,
        "sha256": {k: sha256(v) for k, v in named.items()},
        "commit": commit(), "host": os.environ.get("HOSTNAME", "unknown"), **extra,
    }, indent=2))


def build(data_name: str, rig: str, clip: str | None, out: Path, all_frames: bool = False,
          floor: bool = False) -> Path:
    """Write the stage files of one clip and ``case.json``; returns the run directory.
    ``floor`` swaps the stages for the source clip alone, written onto the rest asset with no
    preparation: what the writer and reader cost with nothing of the pipeline in between."""
    data = load_data(data_name)
    skin = rig_take(data, rig)
    stage = out / f".stage_{rig}"
    # a failed earlier build leaves one
    shutil.rmtree(stage, ignore_errors=True)
    action = build_stages(data, rig, stage, clip)
    run = out / f"{rig}__{action}"
    shutil.rmtree(run, ignore_errors=True)
    shutil.move(stage / rig, run)
    stage.rmdir()
    record = RigRecord.load(Path(data.paths.root), rig, rigs_dir=Path(data.paths.rigs))
    suffix = record.asset.suffix
    if floor:
        manifest = SkeletonManifest.load(record.rigs_dir / rig / "manifest.yaml")
        anim = SOURCES.build(data.source).clip(data, manifest, action).anim
        for stale in (*(run / f"{s}{suffix}" for s in STAGES), *run.glob("*.bvh")):
            stale.unlink()
        write_scene(anim, record.asset, run / f"floor{suffix}", fixed=record.fixed)
    stages = ("floor",) if floor else STAGES
    if not floor:
        write_zero(record, run / f"{ZERO}{suffix}")
    scene = open_scene(run / f"{stages[-1]}{suffix}")
    world = scene.world()
    scene.close()
    frames = np.arange(len(world)) if all_frames else sample_frames(world, load_config()["n_frames"])
    clip_take = Take(run / f"1_source{suffix}", index_takes(data, rig)[action].animation)
    source = open_scene(clip_take)
    numbers = frame_numbers(source)
    source.close()
    # The clip's recorded window, in the vendor file's frames; the floor file keeps every frame.
    window = None if floor else record.clip_params.get(action, {}).get("frames", {}).get("window")
    # a written file counts from frame 0, a vendor GLB's keys need not
    if floor and is_glb(clip_take.path):
        window = (0, len(numbers), 1)
    window = None if window is None else tuple(int(x) for x in window)
    numbers = numbers[slice(*window)] if window is not None else numbers
    if len(numbers) != len(world):
        raise ValueError(f"{rig} {action}: the clip's window holds {len(numbers)} frames, the file {len(world)}")
    files = stages + (() if floor else (ZERO,))
    case = Case(data_name, rig, action, {s: run / f"{s}{suffix}" for s in files}, clip_take.path, skin.path,
                frames, numbers[frames], window, floor, clip_animation=clip_take.animation, skin_animation=skin.animation)
    _write_case(run, case, {})
    return run


def load_config() -> dict:
    return yaml.safe_load((CONFIG / "verify.yaml").read_text())


def judge(run: Path, accept_changed: bool = False, sheets: bool = True) -> Report:
    """Run every check on a run directory and write its report. A file that changed since
    `build` raises unless ``accept_changed``: a report must not outlive the file it describes."""
    case = load_case(run)
    case.draw_sheets = sheets
    if sheets:
        # a sheet from an earlier judge must not pass for this one
        for old in (run / "sheets").glob("*.png"):
            old.unlink()
    recorded = json.loads((run / "case.json").read_text())["sha256"]
    named = {"clip_fbx": case.clip_fbx, "skin_fbx": case.skin_fbx, **case.files}
    now = {k: sha256(v) for k, v in named.items()}
    changed = sorted(k for k in now if now[k] != recorded.get(k))
    if changed and not accept_changed:
        raise ValueError(f"{run}: {', '.join(changed)} changed since build (rebuild, or judge with accept_changed=True from Python)")
    meta = json.loads((run / "case.json").read_text())
    report = Report({"data": case.data_name, "rig": case.rig, "action": case.action, "sha256": now,
                     "changed_since_build": changed, "built_by": meta["commit"], "verifier": commit(),
                     "host": os.environ.get("HOSTNAME", "unknown")})
    cfg = load_config() | {"limits": yaml.safe_load((CONFIG / "limits.yaml").read_text()) or {}}
    # a BVH has no mesh: the joints decide
    if case.files.get("file", Path()).suffix == ".bvh":
        kind = "GLB" if is_glb(case.skin_fbx) else "FBX"
        report.run["not_applicable"] = ("C1, C2a, C6, C7-sheets: no mesh in this input; B3-mesh: needs a pipeline BVH in the asset's frames (bvh_checks with a case); C5: reads " + kind + " files, not BVH; "
                                        "C2b, C3, C4: a file has no source clip or stages"
                                        + (f"; B1-layout: the source is {'a' if kind == 'GLB' else 'an'} {kind}, no user BVH layout to match" if case.skin_fbx.suffix != ".bvh" else ""))
        file = case.files["file"]
        report.checks += bvh_checks(file, case.skin_fbx, case.skin_fbx.suffix.lstrip(".").lower() or "fbx", None, cfg,
                                    None if case.run is None else case.run / "blender" / "file.npz", case.skin_animation)
        apply_allowances(report, yaml.safe_load((CONFIG / "allowances.yaml").read_text()) or {})
        report.write(run)
        return report
    report.checks += c1_inventory(case, cfg["inventory_tol"], report.run)
    report.checks += c2a_skin(case, cfg)
    # a file with no source: what needs the source or the stages is not claimed
    if "file" in case.files:
        report.run["not_applicable"] = "C2b, C3, C4: a file has no source clip or stages"
        generated = meta.get("generated")
        if generated:
            report.run["generated_sha256"] = sha256(generated)
            if report.run["generated_sha256"] != meta["generated_sha256"]:
                raise ValueError(f"{run}: {generated} changed since the case was made")
        report.checks += _c5(case, cfg, report.run, generated)
        report.checks += c6_second_reader(case, cfg)
        _sheets(report, case, run)
        apply_allowances(report, yaml.safe_load((CONFIG / "allowances.yaml").read_text()) or {})
        report.write(run)
        return report
    report.run["corpus"] = _corpus(case)
    report.checks += c2b_fidelity(case, cfg)
    report.checks += c3_canonical(case, cfg)
    report.checks += c4_zero(case, cfg, report.run)
    report.checks += _c5(case, cfg, report.run)
    report.checks += c6_second_reader(case, cfg)
    _sheets(report, case, run)
    apply_allowances(report, yaml.safe_load((CONFIG / "allowances.yaml").read_text()) or {})
    report.write(run)
    return report


def _corpus(case: Case) -> str:
    """Says which prepared files a built run read: stage 1 and 2 are not re-run, so a change to them is unseen until rebuilt."""
    rigs = Path(load_data(case.data_name).paths.rigs) / case.rig
    dated = ", ".join(f"{p.name} of {date.fromtimestamp(p.stat().st_mtime)}" for p in (rigs / "preproc.npz", rigs / "skeleton.npz") if p.is_file())
    return f"stage 1 and 2 read from disk, not re-run ({dated})"


def _sheets(report: Report, case: Case, run: Path) -> None:
    """Name the sheets the checks wrote. They are for reading: only a run that should have written some
    and wrote none is `NOT RUN`; a rig with no mesh has nothing to draw."""
    report.run["sheets"] = [str(p.relative_to(run)) for p in case.sheets]
    if case.sheets or not case.draw_sheets:
        return
    if any(c.id == "C2a" for c in report.checks):
        report.checks.append(Check("C7-sheets", Status.NOT_RUN, None, note="no sheet written"))
    else:
        not_applicable(report.run, "C7-sheets: no mesh in this input")


def _c5(case: Case, cfg: dict, run: dict, generated: str | None = None) -> list[Check]:
    """C5 on the round trip (a built run) or the file (`file`). Stability needs the clip the file should be:
    the corpus clip of a built run, or ``generated`` (`file --clip`, the generator's .npz); without one it is NOT RUN."""
    path = case.files.get("4_roundtrip") or case.files.get("file")
    if case.floor or path is None:
        return [Check(f"C5-{k}", Status.NOT_RUN, None, note="needs a file under test") for k in (*C5, "joints", "stability")]
    if not (case.data_name and case.rig):
        return [Check(f"C5-{k}", Status.NOT_RUN, None, note="needs --rig and --data for the rig's vendor limits") for k in (*C5, "joints", "stability")]
    try:
        limits = rig_limits(case.data_name, case.rig, cfg)
    except Exception as error:
        # a GLB rig whose bind or records cannot be read has no limits
        if not is_glb(path):
            raise
        out = [Check(f"C5-{k}", Status.NOT_RUN, None, note=f"no limits: {type(error).__name__}: {error}") for k in (*C5, "joints")]
    else:
        out = c5_sanity(path, case.rig, limits, run)
    if "file" in case.files and generated is None:
        return out + [Check("C5-stability", Status.NOT_RUN, None, note="no clip to compare with: pass --clip CLIP.npz (the generator's output)")]
    data = load_data(case.data_name)
    root = Path(data.paths.root)
    prepared = RigidBodyAnimation.load(generated or root / "clips" / case.rig / f"{case.action}.npz").as_rigid_body(joint_translation="drop")
    return out + [c5_stability(path, RigRecord.load(root, case.rig, rigs_dir=Path(data.paths.rigs)), prepared, data, cfg)]


def _vendor_clip(file: Path, data, rig: str) -> Take | None:
    """The rig's vendor clip a BVH was exported with (same action name), the source its joints compare with."""
    return index_takes(data, rig).get(file.stem.lstrip("_"))


def _reference_take(file: Path, reference: Path | None, data_name: str, rig: str) -> Take:
    """The vendor file ``file`` is judged against, and which clip of a GLB: the rig's rest clip, or for a BVH its own
    vendor clip. A GLB nobody else knows gives its first clip (its mesh, skin and binds hold for all of them), but a BVH,
    which compares joints, needs its own: the one named like it. None is left for `judge` to report."""
    bvh, known = file.suffix == ".bvh", []
    if reference is None or (is_glb(reference) and data_name and rig):
        data = load_data(data_name)
        known = [t for t in (_vendor_clip(file, data, rig) if bvh else None, rig_take(data, rig)) if t is not None]
    if reference is None:
        return known[0]
    if not is_glb(reference):
        return Take(reference)
    same = next((t for t in known if t.path.is_file() and t.path.samefile(reference)), None)
    if same is not None:
        return Take(reference, same.animation)
    try:
        takes = GLB.read(reference, animation=None).takes()
    except Exception:  # noqa: BLE001 - judge reports an unreadable reference
        return Take(reference)
    if bvh and len(takes) > 1:
        return Take(reference, takes.get(file.stem.lstrip("_")))
    return Take(reference, next(iter(takes.values()), None))


def file_case(file: Path, reference: Path | None, out: Path, data_name: str = "", rig: str = "", clip: Path | None = None) -> Path:
    source = _reference_take(file, reference, data_name, rig)
    run = out / f"{file.stem}_{hashlib.sha256(str(file.resolve()).encode()).hexdigest()[:8]}"
    run.mkdir(parents=True, exist_ok=True)
    try:
        # B4's frames: evenly spaced, the first and last included
        if file.suffix == ".bvh":
            frames = np.unique(np.linspace(0, len(BVH.read(file).rotations) - 1, load_config()["n_frames"]).round().astype(int))
        else:
            scene = open_scene(file)
            try:
                frames = sample_frames(scene.world(), load_config()["n_frames"])
            finally:
                scene.close()
    except Exception:  # noqa: BLE001 - judge reports an unreadable file
        frames = np.zeros(0, dtype=int)
    _write_case(run, Case(data_name, rig, file.stem, {"file": file}, source.path, source.path, frames, frames,
                          clip_animation=source.animation, skin_animation=source.animation),
                {} if clip is None else {"generated": str(clip), "generated_sha256": sha256(clip)})
    return run


def missing_folder(data_name: str) -> Path | None:
    """The first folder that shows a dataset's corpus is not on this machine: the vendor files, then what is derived
    from them. Git holds neither. A corpus that is there but broken has both, and its rigs still fail."""
    paths = load_data(data_name).paths
    return next((folder for folder in (Path(paths.raw), cache_dir(paths.root)) if not folder.is_dir()), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data")
    b.add_argument("--rig")
    b.add_argument("--clip")
    b.add_argument("--smoke", action="store_true", help="the smoke set of configs/verify/verify.yaml: every dataset under `smoke:`, or --data only")
    b.add_argument("--all-frames", action="store_true")
    b.add_argument("--floor", action="store_true", help="the source clip alone on the rest asset, to measure the float floor")
    b.add_argument("--out", type=Path, default=Path("tmp/verify"))
    f = sub.add_parser("file")
    f.add_argument("file", type=Path, help="an FBX, GLB or BVH")
    f.add_argument("--reference", type=Path, help="the vendor file it is judged against, in the same format (a BVH: any of the three)")
    f.add_argument("--rig")
    f.add_argument("--data")
    f.add_argument("--clip", type=Path, help="the generator's clip (.npz) the file should be, for C5-stability")
    f.add_argument("--out", type=Path, default=Path("tmp/verify"))
    f.add_argument("--case-only", action="store_true", help="write the case and print its directory, judge nothing (verify_motion.sh judges after Blender)")
    j = sub.add_parser("judge")
    j.add_argument("dir", type=Path)
    args = parser.parse_args()

    if args.command == "build":
        if not (args.smoke or args.rig):
            parser.error("build needs --rig R or --smoke")
        wanted, gone = [], {}
        if args.smoke:
            smoke = load_config()["smoke"]
            extra = smoke.pop("extra", {})  # what is left is dataset -> rigs
            if args.data and args.data not in smoke:
                parser.error(f"--smoke: no dataset {args.data} under `smoke:` in {CONFIG / 'verify.yaml'} (it has {', '.join(smoke)})")
            wanted = [args.data] if args.data else list(smoke)
            gone = {d: folder for d in wanted if (folder := missing_folder(d))}
            jobs = [(d, r, c) for d in wanted if d not in gone for r in smoke[d] for c in [None, *extra.get(r, [])]]
        else:
            jobs = [(args.data or "truebones", args.rig, args.clip)]
        failed, built = [], Counter()
        for data, rig, clip in jobs:
            try:
                print(build(data, rig, clip, args.out, args.all_frames, args.floor), flush=True)
                built[data] += 1
            except Exception as error:  # noqa: BLE001 - one rig must not cost the others
                failed.append(rig)
                print(f"{rig}: FAILED {type(error).__name__}: {error}", flush=True)
        for d in wanted:
            if d in gone:
                print(f"smoke: {d} skipped, no folder {gone[d]}", flush=True)
            else:
                print(f"smoke: {d}, {built[d]} of {sum(job[0] == d for job in jobs)} runs built", flush=True)
        if args.smoke and not jobs:
            raise SystemExit("smoke: nothing to judge, no corpus of the smoke set is on this machine")
        raise SystemExit(f"failed: {', '.join(failed)}" if failed else 0)
    if args.command == "file" and not (args.reference or (args.rig and args.data)):
        parser.error("file needs --reference, or --rig and --data")
    for given in [args.file, args.reference, args.clip] if args.command == "file" else []:
        if given is not None and not given.is_file():
            parser.error(f"{given}: no such file")
    run = file_case(args.file, args.reference, args.out, args.data or "", args.rig or "", args.clip) if args.command == "file" else args.dir
    if args.command == "file" and args.case_only:
        print(f"{run}: case", flush=True)
        raise SystemExit(0)
    runs = [run] if (run / "case.json").is_file() else sorted(p.parent for p in run.glob("*/case.json"))
    if not runs:
        raise SystemExit(f"{run}: no case.json here or in a subdirectory")
    code = 0
    for p in sorted(run.iterdir()) if run.is_dir() and run not in runs else []:
        if p.is_dir() and not p.name.startswith(".") and not (p / "case.json").is_file():
            print(f"{p}: ERROR no case.json", flush=True)
            code = 1
    for r in runs:
        try:
            report = judge(r)
        except Exception as error:  # noqa: BLE001 - one run must not cost the others
            print(f"{r}: ERROR {type(error).__name__}: {error}", flush=True)
            code = 1
            continue
        print(f"{r}: {report.verdict.value}\n{report.summary()}every line in full: {r}/report.txt; sheets: {r}/sheets/\n", flush=True)
        code = code or report.exit_code
    raise SystemExit(code)


if __name__ == "__main__":
    main()
