<p align="center">
  <img src="https://raw.githubusercontent.com/LuCazzola/PoseYdon/main/assets/media/logo_poseydon.png" alt="PoseYdon" width="560">
</p>

<p align="center">
  <b>Research infrastructure for neural motion.</b><br>
  Generation, editing, in-betweening and cross-topology retargeting —
  one representation, one training loop, one set of contracts.
</p>

---

MDM is the cornerstone of this field and deserves to be. It is also five years of
accumulated assumptions: feature layout, joint counts, skeleton metadata, loss
composition and sampling behaviour are fixed in constants or inlined into forward
passes. Every new dataset is a fork, every ablation a patch, and every follow-up
reimplements the preprocessing slightly differently — differences that stay
invisible until the numbers disagree.

PoseYdon is a fresh starting point. It keeps what the lineage got right — the
diffusion formulation, the 13-dimensional per-joint representation, the
graph-attention backbone — and rebuilds the scaffolding so the interesting parts
are the parts you change:

```bash
uv run poseydon train                                  # defaults
uv run poseydon train --process flow                   # flow matching instead of diffusion
uv run poseydon train --features.blocks [rot6d_joint,heading,local_vel]   # a different representation, no re-ingest
uv run poseydon retarget --content Flamingo/onelegbent --target Scorpion
```

The process, the feature set, the model and the loss are separate objects the
config composes — not flags bolted onto a monolith.

## Verified against the work it builds on

A rewrite claiming faithfulness is worth nothing unless it is measured. While
it was ported, parity tools drove **both** this code and the published
implementation from the same weights and the same noise:

| | agreement |
|---|---|
| features, 7 rigs, every block | ~1e-6, foot contact **bit-exact** |
| DDPM sampling, 200 frames × 100 steps | **2.97e-06** relative |
| DDIM sampling, 200 frames × 100 steps | **8.39e-07** relative |

Where PoseYdon deliberately differs — invertible preparation, centred
per-channel normalization, a constant-channel guard — it is documented as a
choice with the measurement behind it.

## Start here

To use PoseYdon in your own folder, install it from this repository. It needs Linux x86-64, Python 3.11 and git:

```bash
pip install "git+https://github.com/LuCazzola/PoseYdon"
poseydon list
```

To work on PoseYdon itself, clone it.

Linux x86-64 and [uv](https://docs.astral.sh/uv/) are the only host requirements;
`uv run` builds `.venv` (Python 3.11, CUDA torch) from `uv.lock` on first use.

```bash
uv run poseydon list
uv run pytest -q
uv run ruff check
scripts/fetch_unimate_annotations.sh   # UniMate's clip annotations into data/_raw/UniML3D/
```

Rendering a skinned character needs Blender, and FBX needs the Autodesk FBX SDK,
which is free to use but may not be redistributed. Read Autodesk's license
(https://aps.autodesk.com/developer/overview/fbx-sdk), then fetch both yourself:

```bash
scripts/fetch_third_party.sh --accept-fbx-license   # Blender 4.1 and the SDK wheel into third_party/ (gitignored)
uv sync --group fbx
```

| | |
|---|---|
| [Design rationale](https://lucazzola-docs.github.io/PoseYdon/user-guide/) | how the pieces fit, and why they are separate |
| [The round trip](https://lucazzola-docs.github.io/PoseYdon/user-guide/round-trip/) | a character in, generated motion back out on that same character |
| [Agent Guide](https://lucazzola-docs.github.io/PoseYdon/agent-guide/) | the map of the repo, recipes, testing, glossary |
| [Documentation](https://lucazzola-docs.github.io/PoseYdon/) | the whole site: guides, the map of the repo, issues & ideas, API |

## Layout

```
src/poseydon/
├── core/          contracts: spec, batch, anim, skeleton, topology, rotations
├── io/            BVH and FBX read and write, rendering
├── ingest/        alignment, corpus index, pipeline
├── features/      extractors, assembly, recovery
├── conditioners/  topology, tpose, joint names, normalization statistics
├── data/          windowing, dataset, collate, normalization
├── models/        base, anytop, modiffae
├── process/       gaussian diffusion, flow matching
├── losses/        simple, geodesic, footskate, kl
├── solvers/       batched inverse kinematics
├── sampling/      samplers and step-level controls
├── ops/           generate, inbetween, blend, retarget
└── training/      task, Lightning wrappers, validation, config wiring
```
