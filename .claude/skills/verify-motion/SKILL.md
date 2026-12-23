---
name: verify-motion
description: Judge an FBX, GLB or BVH file against the user's rig with the motion verifier. Use before changing, and before calling done, any work on src/poseydon/io, build, export or reduction, rest poses, rig manifests or tools/build_rest_fbx.py; and before any claim that a pose, mesh, skin, reference frame or the round trip is right.
---

# Verify motion

The returned FBX, GLB or BVH file is the contract. The verifier reads it as a user's tool would and compares it
with the user's rig, the source of truth. Its report is the only evidence a claim about motion or a mesh rests on.

## Steps

1. **Pick the rigs** your change can reach (table below), not the whole corpus, and say which you picked.
2. **Baseline.** Before you change anything, run the verifier on them and keep the run directory
   (`--out tmp/verify/<name>-before`). Lines already red are known; your change is judged by what moves.
3. **Change, then run again** on the same rigs and clips, into another `--out`. Run `--smoke` before you call
   a change to shared code done. Do not edit code or data while a run is going: it reads them live.
4. **Read the sheets.** Open every `sheets/*.png` of a line you are about to report on, with your Read tool.
   A mesh coloured above the blue end, or placed off the grey reference, is a finding even when the numbers
   pass. Iterate until the sheets look right; the owner is not the feedback loop.
5. **Report.** Quote the report: rig, clip, check id, status, value. "Done" names exactly what ran; a sample of
   rigs is a sample, never the corpus.

Done means: every line the change could affect is PASS or ALLOWED on the rigs you name, the sheets were read, and
every remaining red is reported as a finding with its rig, clip, check and value.

## Commands

They run the SDK side with `uv run` (`uv sync --group fbx` first) and Blender from
`third_party/blender` or `$BLENDER` (`scripts/fetch_third_party.sh --accept-fbx-license` fetches both).

```bash
scripts/verify_motion.sh --rig Camel [--clip bite] [--data truebones] [--out DIR]   # build, read in Blender, judge
scripts/verify_motion.sh --rig 32b24ee2dcc94671afadca8760492cef --data objaverse   # a GLB rig, without the SDK
scripts/verify_motion.sh --smoke [--data unimate]                       # the smoke set in configs/verify/verify.yaml (--data: that dataset's rigs only)
scripts/verify_motion.sh file OUT.fbx --rig Camel --data truebones --clip GEN.npz    # a file with no source (generated motion)
scripts/verify_motion.sh file OUT.bvh --reference USER.bvh             # a BVH, with or without a mesh
```

- `--data` defaults to `truebones`; `--clip` to the rig's first training clip that has a vendor FBX. A wrong
  `--clip` lists the ones the rig has.
- `file` paths are absolute or relative to the checkout root (the script runs from there).
- The exit status is 0 only when every line is PASS or ALLOWED. The console prints one short line per check;
  each run directory (`<out>/<Rig>__<clip>/`, `--out` defaults to `tmp/verify`) holds the full `report.txt`,
  `report.json` and `sheets/`.
- **Time:** about 4 minutes a rig. The first run on a rig also measures C5's limits on every vendor clip of
  that rig (about 20 s a clip: 10 minutes for a 30-clip rig), cached in `tmp/verify/limits/`.

## What a run does and does not exercise

`--rig` takes the rig's prepared clip and records **from disk** (`data/<D>/clips/`, `rigs/<Rig>/preproc.npz`,
`skeleton.npz`, the rest asset) and runs the rest live: reduction applied, restore, placement, the FBX and BVH
writers and readers.

| Your change is in | A run judges it | First do |
|---|---|---|
| `src/poseydon/io`, `src/poseydon/export`, applying a reduction | yes, live | nothing |
| stage 1 (`src/poseydon/build`, a `prepare:` chain, a manifest) or which joints stage 2 keeps | **no: the old corpus on disk is judged, and passes** | rebuild that rig's stage 1 and 2 (`docs/parallax/pages/agent-guide/recipes.md`); that rewrites the live corpus, so ask the owner first |
| a rest pose, `tools/build_rest_fbx.py` | only after the asset is rebuilt | `uv run tools/build_rest_fbx.py --data D Rig`, then stage 1 and 2 as above |

**GLB rigs (objaverse) are judged too**, and need no FBX SDK: `--data objaverse --rig <rig>`. The GLB writer uses the
same reader, so only C6 can show an error common to both. C6 can also be red on a correct GLB file.

**A rig needs a rest asset that names its vendor file.** `<Rig>: FAILED LookupError: ... records no source_fbx`
means the asset predates that record. Rebuilding it adds the record and has left every other array identical on
the rigs tried; keep a copy of `data/<D>/cache/rigs/<Rig>/` and compare if the change you are judging touches it:

```bash
uv run tools/build_rest_fbx.py --data truebones Horse
```

Rigs worth picking, by what they exercise: Goat (root fold, a clean baseline), Dog (still joints), Camel, Crow,
Tukan, Horse, Trex (promoted root: a ground locator the file holds at rest), Bear (twist joints), Anaconda,
KingCobra (no limbs; KingCobra's reference skin is a repaired copy), Spider (many legs), unimate Scorpion2
(no `rest_relative`: the bind is the rest pose).

## Reading a report

- **Statuses:** `PASS`, `FAIL`, `ALLOWED` (an owner-set allowance covers it; nothing else sets it), `NOT RUN` (the check could not
  run; the verdict is then not PASS). Checks that cannot apply to the input, such as mesh checks on a meshless
  BVH, are listed under `not_applicable` instead.
- **Evidence**, strongest first: `independent` (vendor files, Blender), `derived` (vendor-calibrated limits, an
  authored T-pose), `pipeline` (built by the code under test: never proof on its own), `driven` (a BVH driving a
  skin through the writer).
- **C6 (Blender) is a side check:** its lines are marked `(side, not judged)` and never change the verdict. Blender's FBX
  reading is a second opinion; the source decides. Report a C6 red as information, never as the file being wrong.
- **C2b traced vs untraced:** traced loss is what the stage laws in `tools/verify/laws.py` explain, and is fine;
  untraced error is the verdict. The traced line names its sources stage by stage (`by source:` in the note, `by_stage` in `report.json`). A lossy stage with no law gives `NOT RUN`, and the fix is a law, not a tolerance.
- **`file` on an FBX without `--clip`** always ends `NOT RUN` (`C5-stability` has nothing to compare with):
  pass the generator's `.npz`, or report the verdict as it is.
- **`file` on a BVH** has no loss laws: `B2-joints` wants the file equal to its reference. The pipeline's own
  `4_roundtrip.bvh` against the source BVH is red by the traced losses alone (held locator, rigid bones); judge
  the round trip through its FBX (`--rig`), and use the BVH path for a file that should equal its reference.
- What each check covers, its blind spots and its tolerances: `docs/parallax/pages/user-guide/verification.md`.

## Red is a finding

A red line means the file or the verifier is wrong; find out which and report it. Before diagnosing one, look
for it among the open issues (`gh issue list --search "<Rig> in:title,body"`): several smoke rigs are red at
baseline and ticketed. Checks, tolerances and the mutation rows in `tests/test_verify.py` change only when the
requirement changes and the owner was told. Allowances (`configs/verify/allowances.yaml`) and symmetry limits
(`configs/verify/limits.yaml`) are the owner's: propose them with the evidence, and leave the files as they are.
