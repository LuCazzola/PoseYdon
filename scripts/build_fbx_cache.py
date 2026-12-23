"""Read a dataset's FBX or GLB clips once and cache what later stages need (FBX: with the FBX SDK).

    uv run scripts/build_fbx_cache.py [--data unimate|truebones] [--species Alligator ...] [--clips Alligator-Big_Mouth ...] [--print] [--force]

One ``.npz`` per clip of the dataset's clip index, at ``<source.cache>/<Rig>/<Action>.npz``: node names, parents,
types, the world matrix of EVERY node at every integer frame of the key range, the world bind, the key range, fps,
up axis and a per-node skin weight summary. Everything after this runs with no SDK.

A clip whose cache holds the source's size and mtime is skipped. KingCobra is read from repaired copies.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from poseydon.build.corpus import cache_dir
from poseydon.build.sources import fbx_index, index_animations
from poseydon.config import load_data

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "data" / "_raw" / "UniML3D" / "truebones_annotations" / "scripts" / "probes"
# UniMate's action_frame_range rounding
FRAME_RANGE_EPS = 1e-3
# for KingCobra's walk.fbx: docs/parallax/pages/agent-guide/recipes.md, "What the dataset tools decide"
DONOR = "run.fbx"


def repaired(source: Path, cache: Path) -> Path:
    """``source``, or a repaired copy of it under ``cache`` when its species needs one."""
    if source.parent.name != "KingCobra":
        return source
    out = cache / "repaired" / "KingCobra" / source.name
    if not out.exists() or out.stat().st_mtime < source.stat().st_mtime:
        # Repair a scratch copy and rename it on success, so a failure midway
        # is redone next run instead of read as a repaired file.
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.stem + ".part.fbx")
        try:
            shutil.copy(source, part)
            if source.name == "walk.fbx":
                probe("fbx_graft_mesh.py", "--donor", str(source.parent / DONOR), "--bind", "donor", str(part))
                define_types(part, source.parent / DONOR)
            probe("fbx_strip_variant.py", "--keep", "A01", str(part))
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    return out


def define_types(target: Path, donor: Path) -> None:
    """Declare in ``target``'s Definitions the object types the graft added.

    The graft inserts Geometry and Pose objects but leaves them undeclared, and
    the SDK then drops them (``walk.fbx`` read back with no mesh and skin
    geometry None) though the probes' own parser sees them. The declarations are
    copied from the donor, which has them.
    """
    sys.path.insert(0, str(PROBES))
    from fbx_graft_mesh import copy_node, parse, serialize, sval, top

    tree, source = parse(str(target)), parse(str(donor))
    have = {sval(c.props[0]) for c in top(tree, b"Definitions").children if c.name == b"ObjectType"}
    for c in top(source, b"Definitions").children:
        if c.name == b"ObjectType" and sval(c.props[0]) in {b"Geometry", b"Pose"} - have:
            top(tree, b"Definitions").children.append(copy_node(c))
    target.write_bytes(serialize(tree))


def probe(script: str, *args: str) -> None:
    try:
        subprocess.run([sys.executable, str(PROBES / script), *args], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{script} failed: {error.stderr.strip()[-500:]}") from error


def read(path: Path, animation: tuple[int, ...] = (0,)) -> dict:
    """The cache entry of one clip: an FBX's first take, or the ``animation`` indices of a GLB."""
    if path.suffix.lower() == ".glb":
        from poseydon.io.gltf import GLB

        return _read(GLB.read(path, animation=animation))
    # needs the FBX SDK (`uv sync --group fbx`)
    from poseydon.io.fbx import FBX

    fbx = FBX.read(path)
    try:
        return _read(fbx)
    finally:
        # ~1,100 scenes in one process
        fbx.close()


def _read(fbx) -> dict:
    start, stop = fbx.key_range()
    frames = np.arange(math.floor(start + FRAME_RANGE_EPS), math.ceil(stop - FRAME_RANGE_EPS) + 1)
    skins = fbx.skins()
    n = len(fbx.nodes)
    return dict(
        names=np.array(fbx.names), parents=fbx.parents, types=np.array(fbx.node_types()),
        frames=frames, world=fbx.world(frames), key_range=np.array([start, stop]),
        bind=fbx.bind_matrices(), fps=fbx.fps, up_axis=fbx.up_axis(),
        skin_mesh=np.array([s.mesh for s in skins], dtype=str),
        skin_vertices=np.array([s.n_vertices for s in skins], dtype=int),
        skin_max=np.array([s.max_weight for s in skins]).reshape(len(skins), n),
        skin_sum=np.array([s.weight_sum for s in skins]).reshape(len(skins), n),
    )


def summary(d) -> str:
    skeleton = int((d["types"] == "eSkeleton").sum())
    return (f"{skeleton} nodes ({len(d['names'])} total), {len(d['frames'])} frames, "
            f"{d['fps']:g} fps, up {d['up_axis']}\n{len(d['skin_mesh'])} skin"
            + "".join(f"\n  {m}: {v} vertices" for m, v in zip(d["skin_mesh"], d["skin_vertices"])))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="unimate", help="configs/data/<name>.yaml with an `fbx_cache` source")
    ap.add_argument("--species", nargs="*", default=[])
    ap.add_argument("--clips", nargs="*", default=[], help="normalized names, e.g. Alligator-Big_Mouth")
    ap.add_argument("--print", action="store_true", help="read and print each clip's summary; write nothing")
    ap.add_argument("--force", action="store_true", help="recache clips that are up to date")
    args = ap.parse_args()

    data = load_data(args.data, configs=ROOT / "configs")
    raw, cache = ROOT / data.paths.raw / "source", ROOT / data.source.cache
    rows = [(species, action, file) for species, action, file in fbx_index(ROOT / data.source.index)
            if (not args.species or species in args.species)
            and (not args.clips or f"{species}-{action}" in args.clips)]
    animations = index_animations(ROOT / data.source.index)
    done = failed = skipped = 0
    for species, action, file in rows:
        source = raw / file
        out = cache / species / f"{action}.npz"
        stat = source.stat()
        if not args.print and not args.force and out.exists():
            with np.load(out) as old:
                if int(old["source_size"]) == stat.st_size and float(old["source_mtime"]) == stat.st_mtime:
                    skipped += 1
                    continue
        t0 = time.time()
        try:
            d = read(repaired(source, cache_dir(ROOT / data.paths.root)), animations.get((species, action), (0,)))
        except Exception as error:  # noqa: BLE001 - one bad clip must not stop a long run
            failed += 1
            print(f"FAILED {species}-{action}: {error!r}", flush=True)
            continue
        if args.print:
            print(f"{species}-{action}: {summary(d)}")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **d, source=str(source), source_size=stat.st_size,
                                source_mtime=stat.st_mtime)
        done += 1
        print(f"{species}-{action}: {time.time() - t0:.0f}s", flush=True)
    print(f"{done} cached, {skipped} skipped, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
