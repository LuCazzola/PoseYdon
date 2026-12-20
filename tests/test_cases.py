"""Every variation of the synthetic GLB corpus must end as it declares (`tests/synthetic_glb.py`)."""

from __future__ import annotations

import json

import pytest
import synthetic_glb as corpus

from poseydon.export.rig import RigRecord


def test_each_variation_ends_as_declared(request):
    if request.config.getoption("--dataset") != corpus.NAME:
        pytest.skip(f"the declared variations are {corpus.NAME}'s")
    index = {}
    for line in (corpus.ROOT / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        index[row["skeleton"], row["action"]] = row["n_frames"]
    dropped = json.loads((corpus.ROOT / "dropped.json").read_text())

    for rig in corpus.RIGS:
        kept = {action for name, action in index if name == rig.name}
        if rig.expect != "kept":
            assert not kept, f"{rig.name} ({rig.seen}) is in the index"
            assert dropped.get(rig.name, "").startswith(rig.expect), f"{rig.name} ({rig.seen}): recorded as `{dropped.get(rig.name)}`"
            continue
        assert kept == {take.action for take in corpus.TAKES if isinstance(rig.outcome(take), int)}, f"{rig.name}: the index holds {sorted(kept)}"
        record = RigRecord.load(corpus.ROOT, rig.name)
        removed = record.params["prune_unskinned"]
        got = dict(zip(map(str, removed["removed"]), map(str, removed["kind"]), strict=True))
        assert got == corpus.REMOVED, f"{rig.name}: joints no vertex follows were removed as {got}"
        reduced = {op.name: op.kind for op in record.reduction.ops}
        assert reduced == corpus.REDUCED, f"{rig.name}: the reduction removed {reduced}"
        model = set(record.reduction.source_names) - set(reduced)
        lost = [joint.name for joint in rig.joints if joint.skinned and joint.name not in model]
        assert not lost, f"{rig.name}: joints a vertex follows are missing from the model view: {lost}"
        for take in corpus.TAKES:
            what, reason = f"{rig.name}/{take.action} ({take.seen})", dropped.get(f"{rig.name}-{take.action}", "")
            expect = rig.outcome(take)
            if isinstance(expect, str):
                assert (rig.name, take.action) not in index, f"{what}: kept, `{expect}` should drop it"
                assert reason.startswith(expect), f"{what}: dropped by `{reason}`, not by `{expect}`"
            else:
                assert not reason, f"{what}: dropped by `{reason}`"
                frames = index[rig.name, take.action]
                assert abs(frames - expect) <= take.slack, f"{what}: {frames} frames in the index, expected {expect}"
