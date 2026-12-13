"""What a checkpoint was trained with, recorded beside it.

`poseydon sample` reads its config from `configs/sample.yaml`, so a
checkpoint sampled under a different `features:` than it was trained with
produces silent garbage -- the right shapes, the wrong meaning. The recipe
makes that mismatch loud. Plan B's retarget path reads it too, which is why it
lives here and not in the CLI.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import draccus
import yaml

from poseydon.config import TrainConfig, to_dict

RECIPE_FILE = "recipe.yaml"

# How a generated feature tensor is turned back into a skeleton. Training
# configs carry no `reconstruct:` block -- that choice belongs to sampling --
# so the recipe records the method this representation is meant to be inverted
# with unless the config names one of its own.
DEFAULT_RECONSTRUCT = "positions_ik"

# Dotted paths into the decoded config, recorded verbatim. `features` is the
# feature group (blocks and their normalization), included in BOTH
# `train.yaml` and `sample.yaml`; `data.*` is the dataset. What they record is
# the DECLARED policy, not provenance read back out of `rigs/<Rig>/stats.npz`:
# they catch a policy that changed since the checkpoint was trained, not a
# config edited without a rebuild. A recipe written before 2026-10-19 records
# `features` as a bare list, so it fails `check_recipe` against this layout;
# those checkpoints were trained on the corpus rebuilt that day and need
# retraining anyway.
RECORDED: tuple[str, ...] = (
    "features",
    "conditioners",
    "losses",
    "model",
    "process",
    "data.loader.window",
    "data.filter.blacklist",
    "data.paths.root",
    "data.reduce",
)

# The subset whose disagreement changes what the tensor MEANS: the feature
# schema and its width, the conditioning the model was given, the model and
# process themselves, and the reduction and normalization the values were
# measured under, and the corpus (`data.paths.root`): the same schema over the
# rest-relative and the bone-relative corpus has the same width and a
# different meaning. `losses`, `data.loader.window` and `reconstruct` are recorded for
# the record only -- sampling legitimately configures no losses, a different
# window length and a different reconstruction than training did.
#
# Adding a path here does NOT invalidate the recipes already written:
# `check_recipe` ignores a row the recorded side lacks, because a recipe
# cannot disagree about a key that postdates it. That escape is only ONE
# level deep, though -- `_rows` recurses a single level into a block, so a
# leaf value (`model.n_heads`) is its own row but a key added INSIDE a
# nested block (e.g. `model.masking.limbs`, one level under `model`) makes
# the whole block compare as one dict-vs-dict row. An old recipe missing
# that leaf still records the block as a real (smaller) dict, not ABSENT,
# so the comparison is a genuine mismatch and `check_recipe` raises. The
# cost of adding a path here is `load_state_dict` failing later instead of
# here; the cost of adding a key inside an existing checked block is that
# every recipe written before it now fails HERE, immediately.
CHECKED: tuple[str, ...] = (
    "features",
    "conditioners",
    "model",
    "process",
    "data.paths.root",
    "data.reduce",
)


def _select(tree: Mapping, path: str, default: Any = None) -> Any:
    for key in path.split("."):
        if not isinstance(tree, Mapping) or key not in tree:
            return default
        tree = tree[key]
    return tree


def _put(tree: dict, path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    for key in parents:
        tree = tree.setdefault(key, {})
    tree[leaf] = value


def recipe_of(config: Any) -> dict:
    """The mapping recorded for a run, drawn from its decoded config."""
    tree = to_dict(config)
    recipe: dict = {}
    for path in RECORDED:
        _put(recipe, path, _select(tree, path))
    _put(recipe, "reconstruct", str(_select(tree, "reconstruct.name") or DEFAULT_RECONSTRUCT))
    return recipe


def write_recipe(config: Any, run_dir: str | Path) -> Path:
    """Write `<run_dir>/recipe.yaml` and return its path."""
    path = Path(run_dir) / RECIPE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(recipe_of(config), sort_keys=False))
    return path


def read_recipe(path: str | Path) -> dict:
    """Load a recipe from a file, or from `recipe.yaml` inside a directory."""
    path = Path(path)
    if path.is_dir():
        path = path / RECIPE_FILE
    recipe = yaml.safe_load(path.read_text())
    if not isinstance(recipe, dict):
        raise TypeError(f"{path} is not a recipe mapping")
    return recipe


def recipe_from_checkpoint(
    state: Mapping[str, Any], checkpoint: str | Path
) -> dict | None:
    """The recipe a checkpoint carries, else the one written beside its run.

    Checkpoints live in `<run>/checkpoints/`, the recipe in `<run>/`, so the
    fallback looks one directory up as well. Returns None when neither exists:
    a checkpoint from before recipes were recorded is unverifiable, not wrong.
    """
    recorded = state.get("hyper_parameters", {}).get("recipe")
    if recorded is not None:
        return dict(recorded)

    directory = Path(checkpoint).parent
    for candidate in (directory / RECIPE_FILE, directory.parent / RECIPE_FILE):
        if candidate.is_file():
            return read_recipe(candidate)
    return None


#: Placeholder for a key one side has and the other does not, so a missing key
#: reads as missing rather than as a literal `None` someone configured.
ABSENT = "<absent>"


def _rows(path: str, was: Any, now: Any) -> list[tuple[str, Any, Any]]:
    """One row per field that actually differs.

    `model` and `process` are whole config nodes, and printing two nine-key
    dicts in full leaves the reader to diff them by eye -- for a message whose
    entire purpose is to be acted on. Recursing one level turns that into
    `model.dropout: trained with 0.2, configured 0.1`.
    """
    if isinstance(was, Mapping) and isinstance(now, Mapping):
        # A different `type` is a different config GROUP, not nine
        # differing fields: listing the fields of two unrelated models buries
        # the one line the reader can act on.
        if was.get("type") != now.get("type"):
            return [(f"{path}.type", was.get("type", ABSENT),
                     now.get("type", ABSENT))]
        keys = list(was) + [key for key in now if key not in was]
        return [
            (f"{path}.{key}", was.get(key, ABSENT), now.get(key, ABSENT))
            for key in keys
            if was.get(key, ABSENT) != now.get(key, ABSENT)
        ]
    return [(path, was, now)]


def _override_hint(rows: list[tuple[str, Any, Any]]) -> str:
    """The command-line override that would fix a wrong config GROUP.

    `configs/sample.yaml` defaults to `model: anytop` while the run trains
    `modiffae`, so the first person to sample a run checkpoint meets this
    message. Telling them `--model modiffae` is the whole difference between a
    guard that reports a problem and one that answers it.
    """
    hints = []
    for path, was, _ in rows:
        group, _, field = path.rpartition(".")
        if field == "type" and isinstance(was, str):
            # `type: modiffae` is `configs/model/modiffae.yaml`
            hints.append(f"--{group} {was}")
    if not hints:
        return ""
    return "\nThis is a different config group. Re-run with: " + " ".join(hints)


def _complete(path: str, value: Any) -> Any:
    """``value`` with every default of the field at ``path`` filled in, so a recipe that
    records only what its config set (every recipe written before configs were typed)
    compares equal to one that records everything. As written when it does not decode."""
    kind: Any = TrainConfig
    for key in path.split("."):
        hints = typing.get_type_hints(kind)
        if key not in hints:
            return value
        kind = hints[key]
    try:
        return draccus.encode(draccus.decode(kind, value), kind)
    except Exception:  # noqa: BLE001 - a recipe from another schema still compares as written
        return value


def check_recipe(active: Any, recorded: Mapping) -> None:
    """Raise unless a recorded recipe agrees with the configuration in force.

    `active` may be a decoded config or another recipe: both carry the checked
    keys at the same paths.
    """
    active = active if isinstance(active, Mapping) else to_dict(active)
    rows: list[tuple[str, Any, Any]] = []
    for path in CHECKED:
        was = _select(recorded, path, ABSENT)
        now = _select(active, path, ABSENT)
        if was is not ABSENT and now is not ABSENT:
            was, now = _complete(path, was), _complete(path, now)
        if was != now:
            # A key the RECORDED side lacks is a key that postdates the recipe,
            # and a recipe has nothing to say about a key that did not exist
            # when it was written -- otherwise adding one config key rejects
            # every checkpoint already on disk. Scoped to that side only: a key
            # the ACTIVE config lacks is a config that has drifted from the one
            # the checkpoint needs, and still raises.
            rows.extend(row for row in _rows(path, was, now) if row[1] != ABSENT)
    if not rows:
        return

    lines = "\n".join(
        f"  {path}:\n    trained with: {was!r}\n    configured:   {now!r}"
        for path, was, now in rows
    )
    raise ValueError(
        "this checkpoint was trained under a different configuration, and using "
        "it under this one would produce the right shapes with the wrong "
        f"meaning:\n{lines}{_override_hint(rows)}\n"
        "Override the config to match the recipe, or point at a checkpoint "
        "trained under it."
    )
