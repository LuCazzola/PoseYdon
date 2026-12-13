"""Writes ``data/objaverse/clips.csv``: UniMate's Objaverse-XL clips mapped onto the raw GLB files.

One row per clip of UniMate's ``clip_frames.json``: ``rig`` (the asset), ``action`` (UniMate's clip
name), ``file`` (under ``data/_raw/objaverse/source``) and ``animation`` (the GLB animation indices
that make the clip, space-separated). UniMate named its clips after Blender's actions, which a GLB does
not hold, so each clip is matched to one of the file's takes (`GLB.takes`):

1. by name;
2. by name plus ``_<node or skin name>``, the object Blender attached the action to;
3. the only take of an asset with one clip;
4. by length: the unused take with the closest frame count not below the clip's (UniMate removed
   rest-pose frames, so its clip is never longer).

A clip no rule places is listed in ``unmatched.txt`` beside the index and left out.

    docker compose run --rm -T test python tools/write_objaverse_index.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from poseydon.io.gltf import GLB, take_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", default="data/_raw/UniML3D/export/objaverse/clip_frames.json")
    parser.add_argument("--source", default="data/_raw/objaverse/source")
    parser.add_argument("--out", default="data/objaverse/clips.csv")
    args = parser.parse_args()

    wanted: dict[str, list[str]] = {}
    frames = json.loads(Path(args.clips).read_text())
    for clip in frames:
        asset, _, action = clip.partition("-")
        wanted.setdefault(asset, []).append(action)
    source = Path(args.source)
    files = {re.sub(r"[-\s]", "_", p.stem): p for p in sorted(source.rglob("*.glb"))}   # UniMate's `asset_name`
    rows, unmatched, rule = [], [], {"name": 0, "name + node": 0, "only take": 0, "length": 0}
    for asset, actions in sorted(wanted.items()):
        if asset not in files:
            unmatched += [f"{asset}-{a}  # no such file" for a in actions]
            continue
        try:
            glb = GLB.read(files[asset], animation=None)
            takes = glb.takes()
        except Exception as error:  # noqa: BLE001 - one unreadable asset must not stop the index
            unmatched += [f"{asset}-{a}  # unreadable: {error}" for a in actions]
            continue
        suffixes = {take_name(n) for n in (*glb.names, *(s.get("name", "") for s in glb.doc.get("skins", [])))}
        placed: dict[str, tuple] = {}
        for action in actions:
            if action in takes:
                found, how = takes[action], "name"
            else:
                found = [t for name, t in takes.items()
                         if action.startswith(name + "_") and action[len(name) + 1:] in suffixes]
                found, how = (found[0], "name + node") if len(found) == 1 else (None, "")
                if found is None and len(actions) == 1 and len(takes) == 1:
                    found, how = next(iter(takes.values())), "only take"
            placed[action] = (found, how)
        # What no name places goes by length: UniMate's clip is the take's frames minus the rest-pose
        # frames it removed, so each clip takes the unused take with the closest count not below its own.
        free = [t for t in takes.values() if t not in [f for f, _ in placed.values()]]
        length = {t: len(GLB.read(files[asset], animation=t).frames()) for t in free}
        for action in sorted((a for a in actions if placed[a][0] is None), key=lambda a: -frames[f"{asset}-{a}"]):
            fits = sorted((length[t] - frames[f"{asset}-{action}"], k) for k, t in enumerate(free) if length[t] >= frames[f"{asset}-{action}"])
            if fits:
                placed[action] = (free.pop(fits[0][1]), "length")
        for action in actions:
            found, how = placed[action]
            if found is None:
                unmatched.append(f"{asset}-{action}  # takes: {', '.join(list(takes)[:4])}")
                continue
            rule[how] += 1
            rows.append((asset, action, files[asset].relative_to(source).as_posix(), " ".join(map(str, found))))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rig", "action", "file", "animation"])
        writer.writerows(rows)
    (out.parent / "unmatched.txt").write_text("\n".join(unmatched) + ("\n" if unmatched else ""))
    total = sum(len(a) for a in wanted.values())
    print(f"{len(rows)}/{total} clips placed ({rule}), {len(unmatched)} unmatched -> {out}")


if __name__ == "__main__":
    main()
