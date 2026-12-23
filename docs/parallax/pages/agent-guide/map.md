# Map

Where each piece of code lives. Grouped by what the code is for, not by folder. Each
library package has an API page under **API** in the nav.

The repository has two sides. The **library** (`src/poseydon/`) owns every contract but the file
layouts of the FBX cache and the rest assets, which tooling writes
([Design rationale](../user-guide/index.md)). The **tooling** around it (`scripts/`, `tools/`,
`configs/`, `tests/`, `data/`) prepares the data, runs the library and checks its output. Around
both sits the repo's infrastructure: `.github/`, `.githooks/` and `.skills/`, listed under Tooling.

## Library (`src/poseydon/`)

| Area | Path | What it holds |
|---|---|---|
| Contracts | `src/poseydon/core` | `Animation` / `RigidBodyAnimation`, skeleton manifests, `FeatureSpec`, the `MotionBatch`, rotations, FK (numpy and torch), topology relations, the `Registry` |
| File formats | `src/poseydon/io` | BVH (`bvh.py`), FBX through the Autodesk SDK (`fbx.py`), GLB read and written natively (`gltf.py`), the mesh, skin and inventory types both readers return (`scene.py`), stick-figure MP4 (`render.py`), camera and floor framing (`framing.py`) |
| Corpus build | `src/poseydon/build` | stage 1 sources, clip filters, invertible prepare stages, rig cleanup, joint-name labels; stage 2 passes and the clip index; both stages from a data config (`run.py`, `poseydon prepare`) |
| Legacy ingest | `src/poseydon/ingest` | `poseydon ingest` (one-step align and index), plus `align.py` helpers that `build`, `features` and `training` import |
| Features | `src/poseydon/features` | feature blocks, extraction, reduction (the model's lens), recovery and reconstruction back to a skeleton |
| Data loading | `src/poseydon/data` | dataset, windows, per-skeleton normalization, rig-balanced sampler, `collate`, `MotionDataset.from_corpus` |
| Augmentation | `src/poseydon/augment` | structural augmentations (drop or duplicate joints), an `apply_features` hook no shipped augmentation uses yet, and `JointEdit` transport |
| Conditioning | `src/poseydon/conditioners` | topology, T-pose, normalization stats, joint names; T5 name embeddings |
| Models | `src/poseydon/models` | `Denoiser` / `LatentDenoiser`, AnyTop, MoDiffAE; `modules/` holds graph attention, backbone, masking, embeddings |
| Processes | `src/poseydon/process` | Gaussian diffusion (`GaussianDiffusion`) and flow matching |
| Sampling | `src/poseydon/sampling` | DDPM, DDIM and Euler samplers, classifier-free guidance; `controls/` holds inbetween, latent pin and latent mix |
| Operations | `src/poseydon/ops` | generate, inbetween, blend and retarget; `retarget_run.py` is the shared end-to-end retarget |
| A model in Python | `src/poseydon/pipeline.py` | `MotionPipeline`: a checkpoint to motion in memory (`generate`, `inbetween`, `blend`, `retarget`), with no config file and no file written |
| IK | `src/poseydon/solvers` | gradient IK and its objective terms |
| Losses | `src/poseydon/losses` | simple (`SimpleLoss`), geodesic (`GeodesicLoss`), foot skate, KL |
| Training | `src/poseydon/training` | config to objects (`build.py`), `MotionTask`, Lightning wrappers, retarget validation and its metrics, the checkpoint recipe |
| Export | `src/poseydon/export` | `RigRecord`: moving a clip between model view, prepared and source |
| Configuration | `src/poseydon/config.py` | the draccus schemas (`DataConfig`, `TrainConfig`, `SampleConfig`, ...) over `configs/`, and the `--key value` overrides; each registered component's config is generated from its constructor (`src/poseydon/core/registry.py`) |
| Python API | `src/poseydon/api.py` | `prepare`, `train`, `sample`, `export`: the quickstart's four steps as functions of a loaded config, which the commands of those names call; `judge`: every judge's verdict on clip files, with no config; `calibrate`: every judge's threshold, measured on a prepared corpus |
| One rig in Python | `src/poseydon/rig.py` | `Rig`: prepare, features, recover and restore for one character, made from files or loaded from a corpus |
| Judges | `src/poseydon/judge.py` | `JUDGES`: six questions about a clip, answered in bone lengths with no reference clip; `judge_clip` asks them, `stands_in_source` finds the space a clip stands in; `calibrate` sets one judge's threshold from a corpus's values, `read_thresholds` reads the file |
| CLI | `src/poseydon/cli.py` | `poseydon ingest / prepare / train / sample / retarget / export / judge / list` |

## Tooling

| Area | Path | What it holds |
|---|---|---|
| Corpus pipeline | `scripts/process_dataset_truebones.py`, `scripts/build_features.py` | stage 1 (raw to prepared) and stage 2 (features, stats, index) one at a time, with their own report flags; `poseydon prepare` runs both |
| FBX and GLB inputs | `scripts/build_fbx_cache.py`, `tools/build_rest_fbx.py`, `scripts/fetch_third_party.sh`, `tools/write_objaverse_index.py` | read vendor FBX or GLB once into a cache (GLB needs no SDK), map UniMate's Objaverse clips onto the GLB files, build each rig's rest asset, fetch Blender and the SDK into `third_party/` |
| Dataset authoring | `tools/write_rest_pose.py`, `tools/tpose_author.py`, `tools/write_unimate_manifests.py`, `scripts/fetch_unimate_annotations.sh`, `tools/build_joint_name_cache.py`, `configs/text` | rest-pose choice, authored T-poses, UniMate manifests and inputs, the T5 joint-name cache and its name clean-up rules |
| Rendering | `scripts/render_fbx.py`, `scripts/build_stage_samples.py` | skinned MP4 via Blender (`third_party/blender`); one clip per rig at every round-trip stage |
| Motion verifier | `scripts/verify_motion.py`, `scripts/verify_motion.sh`, `tools/verify`, `configs/verify` | judge a returned FBX or GLB against the vendor rig (a GLB needs no SDK); `tools/verify/scene.py` opens and writes either format; `tools/verify/sheet.py` draws the mesh sheets (also used by `tools/tpose_author.py`); agents reach it through the `verify-motion` skill (`.claude/skills/verify-motion/SKILL.md`) |
| Probes | `tools/probe_*.py` | one-off investigations (rig shapes, rest poses, root chains) |
| Configs | `configs` | YAML for the schemas in `poseydon.config`: groups `data`, `features`, `model`, `process`, `trainer`, swapped whole by `--<group> <name>`, plus `train.yaml`, `sample.yaml`, `build.yaml`; `verify/` is plain YAML read by the verifier; `judge/`: one thresholds file per dataset, written by `poseydon judge --calibrate`; and the hand-written T-pose configs `tools/tpose_author.py` reads go in a tpose folder here, one per rig |
| Data | `data` | per dataset: `rigs/<Rig>/manifest.yaml` and `clips/<Rig>/<action>.yaml` labels (tracked for `truebones` only, with its clip index `data/truebones/fbx_clips.csv`, plus `data/_raw/README.md`; `tests/test_rules.py` fails on any other tracked file under `data`; `truebones_bone`, `unimate`, `objaverse`, `synthetic` and `synthetic_glb` are ignored whole); prepared clips, caches and raw vendor files (ignored) |
| Tests | `tests` | `synthetic.py` (the corpus made in code that the suite runs on by default, `configs/data/synthetic.yaml`), `synthetic_glb.py` (the skinned one, `configs/data/synthetic_glb.yaml`) and `test_cases.py` (each of its variations ends as declared), `test_quickstart.py` (train, generate and export on it for every model, and as GLB on `synthetic_glb`; the wheel run outside the checkout; `Rig` against the dataset, `MotionPipeline` against `poseydon sample` and `poseydon retarget`, and the User Guide's Python snippets), `test_roundtrip.py`, `test_verify.py`, `test_sampling.py` (every registered process and sampler against the exact denoiser of Gaussian data; needs no data), `test_gltf.py` (the GLB reader and writer on a file built in the test, then the motion verifier green and red on `synthetic_glb` rigs; needs no SDK), `test_config.py` (every tracked group file decoded in each command that includes it, then command-line overrides through to the recipe check; needs no data), `test_commands.py` (no tracked page or shell script runs a bare `python` outside `uv run`; needs no data), `test_rules.py` (the written repo rules a scan can hold, among them that this map names every package, script and test file; needs no data) (the docs are checked by `docs/parallax/tools/check_docs.py`) |
| Environment | `pyproject.toml`, `uv.lock` | dependencies (opt-in groups `fbx`, `text`), the package metadata (readme, licence, links) and the ruff rules; `third_party/` (ignored) holds Blender and the SDK wheel |
| Night run | `.claude/night` | the first unattended run, replaced by pulsar (below) and kept until the owner removes it; its timer is disabled: `.claude/night/run.sh` (the launcher: it starts only from a clean `main`, with a GitHub token limited to this repository kept outside it, and not while a file named `STOP` sits beside it; it gives each step its own fresh checkout and its own sandboxed agent, runs round after round of triage and issues until 03:30 or until a round starts nothing, and on a night when `main` is red its only work is to mend it), the prompts `.claude/night/rules.md` (every step), `.claude/night/triage.md`, `.claude/night/worker.md`, `.claude/night/repair.md` and `.claude/night/report.md`, `.claude/night/settings.json` (what an agent may do without asking, and its sandbox), and `.claude/night/poseydon-night.timer` with its service (starts the launcher at 22:30; not installed) |
| Scheduled agents | `.skills/pulsar`, `.claude/settings.json` | pulsar: `.skills/pulsar/RULES.md` (what an unattended agent may not do), `.skills/pulsar/PROTOCOL.md` (how each session works), `.skills/pulsar/agents/` (planner, builder, reviewer, reporter, gardener), `.skills/pulsar/constellations/` (which agents run together, and when: only `nightly-dev` is scheduled, at 22:30; their pull requests merge into the branch `agents/pulsar/main`, which the owner merges into `main`), `.skills/pulsar/config.toml` (setup, sandbox, protected files, how long the checks take and whether the reviewer takes the CI's result for them (`[ci]`), whose pull requests the reviewer decides, the GitHub App the agents act as); `.claude/settings.json` runs `.skills/pulsar/hooks/guard.py` before every edit, shell command and MCP (connector) tool call |
| CI | `.github` | `.github/workflows/tests.yml` (ruff, the suite on `synthetic`, and `tests/test_roundtrip.py` with `tests/test_cases.py` on `synthetic_glb`), `.github/workflows/docs.yml` (the docs check and the strict build of a pull request), `.github/workflows/docs-publish.yml` (the site from `main`, after a leak check, into the public repository `LuCazzola-Docs/PoseYdon`), `.github/workflows/claude.yml`, `.github/workflows/pulsar-owner.yml` (posts the status `pulsar/review` on the owner's pull requests, which the reviewer leaves alone), `.github/pull_request_template.md` |
| Development rules | `.skills/azimuth`, `.githooks` | `.skills/azimuth/RULES.md` (how the repo is developed, each rule with what enforces it), `.skills/azimuth/azimuth.toml` (the check commands and the work-state labels), `.skills/azimuth/tickets/` (the ideas table and how tickets work), `.skills/azimuth/tools/` (the ticket scripts, `.skills/azimuth/tools/set_state.py`, `.skills/azimuth/tools/check.py`); `.githooks/pre-push` runs the fast checks |
| Goals | `GOALS.md` | the owner's steering file: the goals in order, each one a GitHub milestone that holds its "done when"; only the owner edits it |
| Docs | `docs/parallax` | this site; `tools/` holds the docs check and preview |
