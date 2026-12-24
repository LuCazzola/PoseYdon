"""Raw clips -> canonical, invertible clips under the entity-first layout (stage 1).

Runs `poseydon.build.run.prepare_clips` (what `poseydon prepare` runs before stage 2) over the dataset
`configs/build.yaml` names (its ``data``), changed by any other `--key value` (`poseydon.config`):

    uv run scripts/process_dataset_truebones.py [--rigs Lion ...] [--data truebones_bone]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from poseydon.build.run import NoCharacterError, prepare_clips
from poseydon.config import CorpusConfig, DataConfig, load


def _float32_end_frames(end: float) -> int:
    """Frames a Blender action ending at key-time ``end`` (frames) gets WITHOUT
    UniMate's ``FRAME_RANGE_EPS``: Blender holds the time as float32, seconds first
    (``f32(f32(ktime / 46186158000) * 30)``), and a plain ``ceil`` adds a frame to
    ``119.0000076``. Measured to reproduce ``clip_frames.json`` on all 1,097 clips."""
    ktime = round(end * 46186158000 / 30)
    return int(np.ceil(np.float32(np.float32(ktime / 46186158000) * np.float32(30)))) + 1


def check_against(reference: Path, data: DataConfig, prepared: dict[str, dict], dropped: dict[str, str],
                  n_written: int, n_frames: int) -> None:
    """Compare the build with UniMate's published Truebones sidecars; print four lines.

    Per-rig and per-clip mismatches, each with the stage or filter responsible,
    go to ``<paths.root>/replication.json``. Joint sets compare the prepared rest
    skeleton's names with ``joint_names.json`` (as sets); export frames compare
    the cached source clip's frame count (before any filter) with
    ``clip_frames.json``.
    """
    names = json.loads((reference / "joint_names.json").read_text())
    expected_frames = json.loads((reference / "clip_frames.json").read_text())
    joints = {}
    for rig, expected in names.items():
        got = prepared.get(rig, {}).get("joints")
        if got is None:
            joints[rig] = {"stage": "rig skipped before the rest skeleton was prepared"}
        elif set(got) != set(expected):
            joints[rig] = {"stage": "source rig cleanup (prune_unskinned / armature rule)",
                           "missing": sorted(set(expected) - set(got)), "extra": sorted(set(got) - set(expected))}
    cache = Path(data.source.cache)
    frames = {}
    for clip, expected in expected_frames.items():
        rig, action = clip.split("-", 1)
        if not (cache / rig / f"{action}.npz").is_file():
            frames[clip] = {"stage": "not in this dataset's clip index", "unimate": expected,
                            "explained_by_float32_end_noise": False}
            continue
        with np.load(cache / rig / f"{action}.npz") as z:
            got, end = len(z["frames"]), float(z["key_range"][1])
        if got != expected:
            frames[clip] = {"stage": "frame range (source)", "ours": got, "unimate": expected,
                            "explained_by_float32_end_noise": _float32_end_frames(end) == expected}
    diameters = {rig: p["diameter"] for rig, p in prepared.items() if abs(p["diameter"] - 2.0) > 1e-9}
    dropped_by = {}
    skip = reference / "filtered_clips.txt"
    for line in skip.read_text().splitlines() if skip.is_file() else ():
        if line.split("#")[0].strip():
            dropped_by.setdefault("skip list", []).append(line.split()[0])
    for clip, reason in dropped.items():
        dropped_by.setdefault(reason.split(":")[0], []).append(clip)
    Path(data.paths.root, "replication.json").write_text(json.dumps(
        {"joint_sets": joints, "export_frames": frames, "diameter": diameters, "dropped_by_filter": dropped_by},
        indent=2, sort_keys=True) + "\n")
    print(f"joint sets: {len(names) - len(joints)}/{len(names)} match")
    explained = sum(f["explained_by_float32_end_noise"] for f in frames.values())
    print(f"export frames: {len(expected_frames) - len(frames)}/{len(expected_frames)} match, "
          f"{explained} of the {len(frames)} others explained (+1 frame, float32 end noise)")
    # UniMate's own training totals are published for Truebones only (1023 clips, 95491 frames).
    of = ("/1023", "/95491") if reference.name == "truebones" else ("", "")
    print(f"training clips: {n_written}{of[0]}, frames: {n_frames}{of[1]}")
    print(f"diameter: {len(prepared) - len(diameters)}/{len(names)} at 2.0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--rigs", nargs="*", default=None, help="rig names to process (default: every rig under paths.rigs)")
    parser.add_argument("--check-against", type=Path, default=None, metavar="DIR",
                        help="UniMate's published sidecars (--data unimate): print the replication report, "
                             "write <paths.root>/replication.json")
    parser.add_argument("--config-name", default="build")
    args, overrides = parser.parse_known_args()
    data = load(CorpusConfig, args.config_name, overrides).data

    try:
        result = prepare_clips(data, args.rigs)
    except NoCharacterError as error:
        raise SystemExit(str(error)) from None
    print(f"\ntotal: {result.clips} clips written across {len(result.rigs)} rigs")
    if data.clips:
        print(f"training clips: {result.clips}, frames: {result.frames}; dropped: {len(result.dropped)}")
    if args.check_against is not None:
        check_against(args.check_against, data, result.prepared, result.dropped, result.clips, result.frames)
    if result.warnings:
        print(f"\n{len(result.warnings)} warning(s):")
        for warning in result.warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
