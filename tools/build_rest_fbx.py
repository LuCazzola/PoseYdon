"""Build each rig's rest asset: its vendor FBX held in the rig's rest pose, or its GLB.

    uv run tools/build_rest_fbx.py [--data truebones|unimate|objaverse] [Rig ...]

Writes, under ``<paths.root>/cache/rigs/<Rig>/``:

- `rest.fbx` or `rest.glb`: the asset `poseydon export` writes onto (`RigRecord.asset`), with the vendor's mesh and skin;
- `rest.npz`: its read, `source_fbx`, and `rest`, every node's world matrix in the rest pose;
- `rest_mesh.npz` (truebones): the mesh at that pose, for `ground: mesh` (`poseydon.build.prepare.PutOnGround`).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scripts.build_fbx_cache import read, repaired

from poseydon.build.corpus import BIND_POSE_ACTION, cache_dir, rig_cache
from poseydon.build.prepare import REST_MESH, similarity
from poseydon.build.sources import REST_CACHE, REST_FBX, REST_GLB, SOURCES, index_animations
from poseydon.config import load_data
from poseydon.core.rotations import quat_to_matrix, rotation_part
from poseydon.core.skeleton import SkeletonManifest
from poseydon.io.bvh import BVH
from poseydon.io.gltf import GLB

ROOT = Path(__file__).resolve().parents[1]
#: Largest disagreement, as a fraction of the extent, between a BVH and an FBX
#: of one clip once calibrated. Above it they are not one motion.
CALIBRATION_TOL = 1e-4
#: Pairs this long are preferred for calibrating (`truebones_rest`).
MIN_PAIR_FRAMES = 10


def world_matrices(anim) -> np.ndarray:
    positions, rotations = anim.global_transforms()
    out = np.zeros((*positions.shape[:2], 4, 4))
    out[..., :3, :3] = quat_to_matrix(rotations)
    out[..., :3, 3], out[..., 3, 3] = positions, 1.0
    return out


def calibrate(bvh: np.ndarray, fbx: np.ndarray):
    """``(scale, rotation, translation, offsets, residual)`` taking ``(F, J, 4, 4)``
    BVH joint worlds onto FBX node worlds of the same joints and frames."""
    scale, rotation, translation = similarity(bvh[..., :3, 3].reshape(-1, 3), fbx[..., :3, 3].reshape(-1, 3))
    offsets = np.linalg.solve(scale * rotation @ bvh[0, :, :3, :3], fbx[0, :, :3, :3])
    mapped = scale * bvh[..., :3, 3] @ rotation.T + translation
    extent = np.ptp(fbx[0, :, :3, 3], axis=0).max()
    linear = np.abs(scale * rotation @ bvh[..., :3, :3] @ offsets - fbx[..., :3, :3]).max() / scale
    residual = max(float(np.linalg.norm(mapped - fbx[..., :3, 3], axis=-1).max() / extent), float(linear))
    return scale, rotation, translation, offsets, residual


def _fbx():
    # the FBX SDK; a GLB rig builds without it
    from poseydon.io.fbx import FBX
    return FBX


def truebones_rest(data, rig: str) -> tuple[Path, dict[str, np.ndarray], str]:
    """The asset, the rest pose's world matrix per FBX node, and a note."""
    raw = ROOT / data.paths.raw / "source"
    manifest = SkeletonManifest.load(ROOT / data.paths.rigs / rig / "manifest.yaml")
    rest = BVH.read(raw / rig / manifest.rest_pose).to_animation().slice(0, 1)
    best = None
    with open(ROOT / data.source.index) as index:
        rows = [row for row in csv.DictReader(index) if row["rig"] == rig]
    for row in rows:
        with np.load(ROOT / data.source.cache / rig / f"{row['action']}.npz") as z:
            if not len(z["skin_mesh"]):
                continue
            names, world = [str(n) for n in z["names"]], z["world"]
        clip = BVH.read(raw / rig / row["bvh"]).to_animation()
        joints = [n for n in clip.names if n in names and n in rest.names]
        frames = min(len(world), clip.n_frames)
        fit = calibrate(world_matrices(clip)[:frames, [clip.names.index(n) for n in joints]],
                        world[:frames, [names.index(n) for n in joints]])
        # A one-frame pair (a T-pose) cannot show the frame change is constant.
        rank = (frames < MIN_PAIR_FRAMES, fit[-1])
        if best is None or rank < best[3]:
            best = (row, fit, joints, rank)
    if best is None:
        raise ValueError("no clip of the index has a skinned FBX")
    row, (scale, rotation, translation, offsets, residual), joints, _ = best
    if residual > CALIBRATION_TOL:
        raise ValueError(f"best pair {row['bvh']} / {row['file']} is off by {residual:.2e} of the extent")
    w = world_matrices(rest)[0, [rest.names.index(n) for n in joints]]
    out = np.zeros_like(w)
    out[:, :3, :3] = scale * rotation @ w[:, :3, :3] @ offsets
    out[:, :3, 3] = scale * w[:, :3, 3] @ rotation.T + translation
    out[:, 3, 3] = 1.0
    asset = repaired(raw / row["file"], cache_dir(ROOT / data.paths.root))
    return asset, dict(zip(joints, out)), f"{manifest.rest_pose} via {row['bvh']} / {row['file']} ({residual:.1e})"


def cleaned(pose: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """``(J, 4, 4)`` world matrices, parents first, with one scale per joint and no offset within a float32 step."""
    out, linear = pose.copy(), pose[:, :3, :3]
    out[:, :3, :3] = rotation_part(linear) * np.cbrt(np.abs(np.linalg.det(linear)))[:, None, None]
    step = np.finfo(np.float32).eps * np.abs(pose[:, :3, 3]).max()
    for j, parent in enumerate(parents):
        if parent >= 0 and np.linalg.norm(out[j, :3, 3] - out[parent, :3, 3]) <= step:
            out[j, :3, 3] = out[parent, :3, 3]
    return out


def bind_rest(data, source, rig: str) -> tuple[Path, dict[str, np.ndarray], str]:
    """The asset, its bind pose's world matrix per joint, and a note: the pose `FbxCache.rest` takes with no rest asset.

    Each joint gets one even scale, because uneven scales on a turned chain are shear, which an FBX node cannot hold.
    A joint within one float32 step of its parent takes the parent's position: the bind matrices are float32, so that
    offset is rounding, and `fold_into_root` would lose it from every clip."""
    armature, first = source._rig(rig)
    with np.load(ROOT / data.source.cache / rig / f"{first}.npz") as z:
        nodes = list(armature.nodes)
        pose = z["bind"][nodes]
        missing = np.isnan(pose).any(axis=(-2, -1))
        pose[missing] = z["world"][0][nodes][missing]
        asset = repaired(Path(str(z["source"])), cache_dir(ROOT / data.paths.root))
    return asset, dict(zip(armature.names, cleaned(pose, armature.parents))), f"bind of {asset.name}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="truebones")
    parser.add_argument("rigs", nargs="*")
    args = parser.parse_args()
    data = load_data(args.data, configs=ROOT / "configs")
    source = SOURCES.build(data.source)
    rigs = args.rigs or source.rigs(data)
    failed = []
    for rig in rigs:
        out = rig_cache(ROOT / data.paths.root, rig)
        out.mkdir(parents=True, exist_ok=True)
        try:
            built, animation = out / REST_FBX, (0,)
            if args.data == "truebones":
                manifest = SkeletonManifest.load(ROOT / data.paths.rigs / rig / "manifest.yaml")
                if manifest.rest_pose is None:
                    asset, world, note = bind_rest(data, source, rig)
                else:
                    asset, world, note = truebones_rest(data, rig)
                scene = _fbx().read(asset)
                rest = {"rest": scene.pose(world, 30.0)}
                scene.write(out / REST_FBX, embed_textures=True)
                scene.close()
            else:
                _, first = source._rig(rig)
                with np.load(ROOT / data.source.cache / rig / f"{first}.npz") as z:
                    asset = repaired(Path(str(z["source"])), cache_dir(ROOT / data.paths.root))
                if asset.suffix.lower() == ".glb":
                    built, animation = out / REST_GLB, index_animations(ROOT / data.source.index)[rig, first]
                    GLB.read(asset, animation=animation).selected().write(built)
                    animation = tuple(range(len(animation)))
                else:
                    scene = _fbx().read(asset)
                    scene.write(built, embed_textures=True)
                    scene.close()
                note, rest = f"bind of {asset.name}", {}
            d = read(built, animation)
            np.savez_compressed(out / REST_CACHE, **d, **rest, source_fbx=np.array(str(asset)))
            if args.data == "truebones":
                index = {n: j for j, n in enumerate(str(x) for x in d["names"])}
                extent = np.ptp([m[:3, 3] for m in world.values()], axis=0).max()
                held = max(np.abs(d["world"][0, index[n]] - m).max() / extent for n, m in world.items())
                scene = _fbx().read(out / REST_FBX)
                vertices = scene.skinned_vertices(0)
                scene.close()
                np.savez_compressed(out / REST_MESH, rest_pose=np.array(manifest.rest_pose or BIND_POSE_ACTION), names=d["names"],
                                    joints=d["world"][0, :, :3, 3], vertices=vertices)
                note += f"; the file holds the pose to {held:.1e}; {len(vertices)} vertices"
        except Exception as error:  # noqa: BLE001 - one rig must not stop the rest
            failed.append(rig)
            print(f"{rig}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        print(f"{rig}: {note}", flush=True)
    print(f"{len(rigs) - len(failed)} built, {len(failed)} failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
