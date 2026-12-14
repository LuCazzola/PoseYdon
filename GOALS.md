# Goals

The owner's steering file. Agents read it before choosing work, and work on the
first goal that is not done. Only the owner edits it.

PoseYdon is a toolbox for deep motion synthesis and editing, from data
processing to model deployment, that people install with pip and use out of the
box, on characters of any shape.

## 1. Gates

Every rule that can be checked is a required check.

**Done when:** each written rule of this repo (code style, package layering, the
public surface, the docs) is enforced by a check a pull request needs to merge,
and the real corpora on the owner's machine are checked every night.

## 2. A library you can pip install

**Done when:** `pip install poseydon` in an empty folder runs the quickstart
(prepare, train, sample, export) with no checkout; the same work is reachable as
one command or as a few lines of Python; and a user's own model, filter or
processing step is used once it is registered, with no edit to the library.

## 3. Generated motion back on the rig

**Done when:** for every registered model, a generated clip returns onto the
source rig as BVH, FBX and GLB, checked in the gate; and every operation
(generate, in-between, blend, retarget) can be built from a config.

## 4. Judged without a person

**Done when:** a machine decides whether a generated clip is acceptable, with no
reference clip and no person; each judge has been shown to fail on a bad clip;
and the morning report carries the verdicts.

## 5. Readable docs and code

**Done when:** no inline comments, short docstrings and the class layout are
lint rules with zero violations, and the docs take a newcomer from install to a
first result.

## Notes from the owner

Short-lived steering: what to favour or leave alone for now. Nothing yet.

