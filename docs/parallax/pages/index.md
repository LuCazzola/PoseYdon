---
description: Where to start in these docs, for people and for agents.
hide:
  - toc
---

![PoseYdon](assets/logo.png){ .px-logo }

# PoseYdon { data-kicker="Start here" }

PoseYdon is a comprehensive toolbox for neural motion synthesis and editing: the `poseydon`
package. It provides a framework to process a vendor's characters and clips, train motion models
on them and run generation, in-betweening, blending and retargeting, to produce controlled and
scalable pipelines. These docs are for the people who build, train and supervise it, and for the
agents working on it.
{ .px-lead }

A few key features it aims for by design:

- **Any shape.** A character of any skeleton goes in; the model reads each skeleton as a map of
  how its joints relate, not as a fixed joint order.
- **Back onto the same rig.** Each preparation step records what it changed, so the way back puts
  new motion onto the vendor's own rig.
- **Parts, not flags.** One YAML config picks the noise process, the model, the feature blocks and
  the losses; one override swaps one part.
- **A recipe in every checkpoint.** A checkpoint records how it was made. Sampling stops when the
  config in force disagrees with it on a part that must match.
- **A second opinion.** A verifier judges each written file against the source character, with laws
  that never import the code they check.

## Map of these docs { data-kicker="Where to start" }

Each part of the docs answers one kind of question. Pick the row that matches yours.

| Section | Read it when you want to... |
|---|---|
| [User Guide](user-guide/index.md) | supervise the system: understand how it is built and why, and check that against your own picture of it. |
| [Agent Guide](agent-guide/index.md) | get something done in the repo: find code, run things, add things. |
| [Ideas](ideas.md) | see the ideas kept for later; bugs are GitHub issues. |
| [API](api/poseydon/index.md) | read a package's docstrings, one page per package. |

## The code is the oracle { data-kicker="Read every page with this" data-box="lead-2" }

**The code is the oracle, docs follow, and neither implies correctness.** These docs describe what
the code does. They make wrong behaviour easier to spot; they do not prove anything is right.
