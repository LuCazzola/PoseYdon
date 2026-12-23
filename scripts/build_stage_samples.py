"""One clip per rig at every stage of the round trip, as BVH and as the rig's own format (FBX or GLB).

    <out>/<Rig>/1_source.{bvh,fbx|glb}      the source clip as read (BVH), the vendor file it was read from
    <out>/<Rig>/2_prepared.{bvh,fbx|glb}    canonical, every joint
    <out>/<Rig>/3_model.{bvh,fbx|glb}       what the model sees, reduced (FBX, GLB: expanded to drive the mesh)
    <out>/<Rig>/4_roundtrip.{bvh,fbx|glb}   back on the user's rig

Every FBX or GLB but 1_ is written onto the rig's rest asset (`RigRecord.asset`), whose
suffix they carry: the same character and mesh, held in the rest pose; 2_ and 3_ show it in
canonical space (`RigRecord.placement`). The clip is the first of the rig's
training clips that has a vendor file in the dataset's clip index, so 1_source
is an independent reference: open it and 4_ side by side and they should agree
up to the losses the round trip makes by design
(docs/parallax/pages/user-guide/round-trip.md). A vendor GLB is copied whole, with every clip it
holds. An FBX rig needs the Autodesk FBX SDK, a GLB rig needs nothing:

    uv run scripts/build_stage_samples.py [--data truebones] [--rigs Camel Flamingo]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from poseydon.build.sources import SOURCES, fbx_index
from poseydon.config import load_data
from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.skeleton import SkeletonManifest
from poseydon.export import RigRecord
from poseydon.features.reduce import apply_reduction
from poseydon.io.bvh import BVH
from tools.verify.scene import write_scene


def build(data, rig: str, out: Path, action: str | None = None) -> str:
    corpus = Path(data.paths.root)
    record = RigRecord.load(corpus, rig, rigs_dir=Path(data.paths.rigs))
    files = {action: file for r, action, file in fbx_index(data.source.index) if r == rig}
    trained = [json.loads(line)["action"] for line in (corpus / "index.jsonl").read_text().splitlines()
               if line and json.loads(line)["skeleton"] == rig]
    if action is None:
        action = next((a for a in sorted(trained) if a in files), None)
    if action is None:
        raise LookupError("no training clip has a vendor file in the clip index")
    if action not in files:
        raise LookupError(f"no clip `{action}` with a vendor file in the clip index; this rig has: {', '.join(sorted(files))}")
    clip = corpus / "clips" / rig / f"{action}.npz"
    prepared = RigidBodyAnimation.load(clip).as_rigid_body(joint_translation="drop")
    model = apply_reduction(prepared, record.reduction)
    restored = record.restore(model, facing_from=action)
    manifest = SkeletonManifest.load(record.rigs_dir / rig / "manifest.yaml")
    source = SOURCES.build(data.source).clip(data, manifest, action).anim

    dest, suffix = out / rig, record.asset.suffix
    dest.mkdir(parents=True, exist_ok=True)
    BVH.from_animation(source).write(dest / "1_source.bvh")
    shutil.copy2(Path(data.paths.raw) / "source" / files[action], dest / f"1_source{suffix}")
    shutil.copy2(clip.with_suffix(".bvh"), dest / "2_prepared.bvh")
    for name, anim in (("2_prepared", prepared), ("3_model", model)):
        placed, space = record.placement(anim, facing_from=action)
        write_scene(placed, record.asset, dest / f"{name}{suffix}", space, record.fixed)
    BVH.from_animation(model).write(dest / "3_model.bvh")
    BVH.from_animation(restored, channels=record.source_channels,
                       leaf_rotations=record.source_channels is None).write(dest / "4_roundtrip.bvh")
    write_scene(restored, record.asset, dest / f"4_roundtrip{suffix}", fixed=record.fixed)
    return action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="truebones", help="a dataset with an `fbx_cache` source")
    parser.add_argument("--out", type=Path, default=None, help="default: tmp/<data>")
    parser.add_argument("--rigs", nargs="*", default=None)
    args = parser.parse_args()
    data = load_data(args.data)
    args.out = args.out or Path("tmp") / args.data
    rigs = args.rigs or sorted(p.parent.name for p in Path(data.paths.rigs).glob("*/preproc.npz"))
    failed = []
    for rig in rigs:
        try:
            print(f"{rig}: {build(data, rig, args.out)}", flush=True)
        except Exception as error:  # noqa: BLE001 - one rig must not cost the others
            failed.append(rig)
            print(f"{rig}: FAILED {type(error).__name__}: {error}", flush=True)
    print(f"\n{len(rigs) - len(failed)}/{len(rigs)} rigs written to {args.out}")
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
