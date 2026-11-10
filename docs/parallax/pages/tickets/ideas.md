# Ideas

Proposed changes and things worth investigating; nothing is broken yet. How tickets
work is in [Tickets](index.md). Newest first.

| ID | Noticed | Where | Issue |
|---|---|---|---|
| `5u64` | 2026-11-10 | `src/poseydon/export/rig.py`, `scripts/process_dataset_truebones.py`, `tools/write_unimate_manifests.py` | A user-upload path for the platform: one entry point that takes a user's file and either registers a new rig (manifest with facing pair and up axis, FBX cache, rest asset, stage 1 and 2) or prepares a new clip of a registered rig with its recorded parameters (record.chain.apply plus the dataset's clip ops), then exports back. Today these are separate scripts, a BVH-only upload cannot go through data=unimate (prune_unskinned needs skin weights), the facing pair comes from UniMate's hand annotation, and per-rig stats would be fitted on the user's few clips. |
| `wbjk` | 2026-11-09 | `src/poseydon/core/animation.py`, `src/poseydon/build/pipeline.py` | Every library call of Animation.as_rigid_body passes joint_translation='drop', so the checked rigid conversion never fails; consider failing (or reporting) when a non-rigid source reaches stage 2. |
| `qwsy` | 2026-11-09 | `tools/verify/report.py` | Let Report.verdict read Evidence: a PIPELINE-evidence check that passes currently counts as PASS, although the Evidence docstring says pipeline evidence is never proof alone. |
| `s8ia` | 2026-11-09 | `tools/verify/case.py`, `tools/verify/checks.py`, `tools/verify/skin.py` | Make the verifier's references independent of pipeline inputs: laws read RigRecord/skeleton.npz decisions (pruned, reduced, still joints), C3/C4 placement reuses poseydon.build.prepare.similarity, and the reference skin copies FBX.skinned_vertices; a wrongly recorded decision is then exempted by the law too. |
