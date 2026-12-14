"""The config path end to end: command-line overrides in, a decoded config out, and its
recipe checked against a checkpoint's (`src/poseydon/config.py`, `training/recipe.py`)."""

import copy
from pathlib import Path

import pytest
import yaml

from poseydon.config import TrainConfig, load, to_dict
from poseydon.training.recipe import check_recipe, recipe_of


def test_overrides_to_recipe_check():
    preset = load(TrainConfig, "train", ["--model", "anytop"])
    # A `.type` switch lands on the group's file of that type, as `--model anytop` does,
    # and one module on the command line is one import.
    switched = load(TrainConfig, "train", ["--model.type", "anytop", "--custom_imports", "json"])
    assert to_dict(switched)["model"] == to_dict(preset)["model"]
    assert switched.custom_imports == ["json"]

    recipe = recipe_of(preset)
    check_recipe(preset, recipe)
    older = copy.deepcopy(recipe)
    older["model"] = yaml.safe_load(Path("configs/model/anytop.yaml").read_text())   # recorded only what YAML set
    check_recipe(preset, older)
    for edit in ({"d_model": 1}, {"no_such_argument": 1}, {"type": None}):
        recorded = copy.deepcopy(recipe)
        recorded["model"].update(edit)
        if edit == {"type": None}:
            del recorded["model"]["type"]
        with pytest.raises(ValueError, match="model"):
            check_recipe(preset, recorded)
