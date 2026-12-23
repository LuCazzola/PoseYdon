---
description: How do you use the parts of PoseYdon in your own Python code?
hide:
  - toc
---

# PoseYdon in Python

Code: `src/poseydon/rig.py`, `src/poseydon/pipeline.py`

You can use each part from your own code, with no config and no prepared corpus.
{ .px-lead }

## A character and a pipeline { data-kicker="The two objects" }

Two objects do most of the work, and both come from `poseydon`:

- `Rig` holds what the toolbox knows about one character.
- `MotionPipeline` loads a checkpoint, and makes or edits clips in memory.

The examples are in [The same path in your own Python](index.md#own-python). They will move to this page.
