# Goals

The owner's steering file. Agents read it before choosing work, and work on the
first goal that is not done. Only the owner edits it.

PoseYdon is a toolbox for deep motion synthesis and editing, from data
processing to model deployment, that people install with pip and use out of the
box, on characters of any shape.

Each goal is a GitHub milestone of the same number. The milestone holds what
"done" means (its "Done when"), the scope and the decisions; the agents work
the milestones by due date, earliest first.

## 1. Gates

Every rule that can be checked is a required check, and the real corpora on the
owner's machine are checked every night.

## 2. A library you can pip install

`pip install poseydon` in an empty folder runs the quickstart, as commands or as
Python, with the user's own registered components.

## 3. Generated motion back on the rig

Every model and every operation returns its clips onto the source rig, built
from a config.

## 4. Judged without a person

A machine decides whether a generated clip is acceptable, with no reference
clip and no person.

## 5. Readable docs and code

The code reads short and alike, and the docs take a newcomer from install to a
first result.

## Notes from the owner

Short-lived steering: what to favour or leave alone for now. Nothing yet.
