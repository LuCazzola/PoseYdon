"""Writes ``data/unimate/rigs/<Species>/manifest.yaml`` for ``--data unimate``.

    uv run tools/write_unimate_manifests.py

Nothing is authored: the facing pair is the species' entry in UniMate's ``face_joint_names.json``, and ``up_axis``
is read from its cached FBX clips. ``body_axis: true`` (Anaconda alone) marks a head and tail pair, the body's
forward axis; it gives ``extra_yaw_deg`` 90. ``rest_pose:`` is null: ``fbx_cache`` takes the rest from the clips'
bind poses. A species with no cached clip is reported and skipped; rerun once it is cached.
``--feet`` adds ``foot_joints``, the joints of ``<built>/<rig>/skeleton.npz`` whose name matches.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

from poseydon.build.sources import FbxCache

# derivation in docs/parallax/pages/agent-guide/recipes.md, "What the dataset tools decide"
BODY_AXIS_YAW_DEG = 90.0


def _pattern(text: str) -> re.Pattern[str]:
    try:
        pattern = re.compile(text, re.IGNORECASE)
    except re.error as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a regular expression: {error}") from error
    if pattern.search(""):
        raise argparse.ArgumentTypeError(f"{text!r} matches the empty string")
    return pattern


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    raw = "data/_raw/UniML3D"
    parser.add_argument("--index", default=f"{raw}/truebones_annotations/clips.csv")
    parser.add_argument("--faces", default=f"{raw}/export/truebones/face_joint_names.json")
    parser.add_argument("--skip", default=f"{raw}/export/truebones/filtered_clips.txt")
    parser.add_argument("--cache", default="data/unimate/cache/fbx")
    parser.add_argument("--out", default="data/unimate/rigs")
    parser.add_argument("--feet", metavar="PATTERN", type=_pattern, help="name rule for foot_joints, any case")
    parser.add_argument("--built", metavar="DIR", help="with --feet, the built rigs to read joint names from [--out]")
    args = parser.parse_args()
    if args.built is not None and args.feet is None:
        parser.error("--built needs --feet")

    faces = json.loads(Path(args.faces).read_text())
    source = FbxCache(args.index, args.cache, args.skip)
    found = {}
    if args.feet:
        built = Path(args.built if args.built is not None else args.out)
        for species in source.rigs():
            path = built / species / "skeleton.npz"
            if path.is_file():
                with np.load(path) as z:
                    found[species] = [str(n) for n in z["names"] if args.feet.search(str(n))]
        if not found:
            parser.error(f"no skeleton.npz under {built}")
        if not any(found.values()):
            parser.error(f"pattern {args.feet.pattern!r} matches no joint under {built}")
    pending, footed, unknown = [], 0, []
    for species in source.rigs():
        cached = sorted((Path(args.cache) / species).glob("*.npz"))
        if species not in faces or not cached:
            pending.append(species)
            continue
        with np.load(cached[0]) as z:
            up_axis = str(z["up_axis"])
        pair, facing = faces[species], {}
        facing["pair"] = {"right": pair["r_hip"]["raw"], "left": pair["l_hip"]["raw"]}
        if not pair["r_hip"]["raw"] or not pair["l_hip"]["raw"]:
            # UniMate found no pair (`source: empty`) and leaves such a rig unturned
            facing = None
        if pair.get("body_axis"):
            facing["extra_yaw_deg"] = BODY_AXIS_YAW_DEG
        manifest = {"skeleton": species, "rest_pose": None, "up_axis": up_axis, "facing": facing}
        if args.feet and species not in found:
            unknown.append(species)
        if found.get(species):
            manifest["foot_joints"] = found[species]
            footed += 1
        path = Path(args.out) / species / "manifest.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    written = len(source.rigs()) - len(pending)
    print(f"wrote {written} manifests -> {args.out}")
    if args.feet:
        print(f"feet: {footed} of {written} manifests name foot_joints (pattern {args.feet.pattern})")
    if unknown:
        more = ", ..." if len(unknown) > 10 else ""
        print(f"feet unknown, no skeleton.npz ({len(unknown)}): {', '.join(unknown[:10])}{more}")
    if pending:
        print(f"skipped, no face pair or no cached clip yet ({len(pending)}): {', '.join(pending)}")


if __name__ == "__main__":
    main()
