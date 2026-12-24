"""The config path end to end: command-line overrides in, a decoded config out, and its
recipe checked against a checkpoint's (`src/poseydon/config.py`, `training/recipe.py`)."""

import copy
import shutil
from pathlib import Path

import draccus
import pytest
import yaml

from poseydon.config import CONFIGS, CorpusConfig, SampleConfig, TrainConfig, load, to_dict
from poseydon.features.reconstruct import RECONSTRUCTORS
from poseydon.training.recipe import DEFAULT_RECONSTRUCT, check_recipe, recipe_of

COMMANDS = {"train": TrainConfig, "sample": SampleConfig, "build": CorpusConfig}


def test_overrides_to_recipe_check(tmp_path):
    # Every tracked file of a group decodes in each command that includes the group, licensed
    # corpora's configs too: otherwise a renamed field breaks them only where the data lives.
    groups = {p.name for p in CONFIGS.iterdir() if p.is_dir()} - {"verify"}   # verify has its own loader
    assert groups and all((CONFIGS / f"{name}.yaml").is_file() for name in COMMANDS)
    for name, schema in COMMANDS.items():
        for group in groups & to_dict(load(schema, name)).keys():
            for path in sorted((CONFIGS / group).glob("*.yaml")):
                load(schema, name, [f"--{group}", path.stem])

    # A preparation reads no loader; training and sampling need one, said when the file is read.
    copied = shutil.copytree(CONFIGS, tmp_path / "configs")
    data = copied / "data" / "synthetic.yaml"
    data.write_text(data.read_text().split("loader:")[0] + "loader: null\n")
    load(CorpusConfig, "build", ["--data", "synthetic"], configs=copied)
    for name in ("train", "sample"):
        with pytest.raises(ValueError, match="loader"):
            load(COMMANDS[name], name, ["--data", "synthetic"], configs=copied)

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
    # Conditioners recorded as bare names (before entries took arguments) still check; an argument differing does not.
    check_recipe(preset, {"conditioners": [entry["type"] for entry in recipe["conditioners"]]})
    narrower = [{**entry, "max_path": 3} if entry["type"] == "topology" else entry for entry in recipe["conditioners"]]
    with pytest.raises(ValueError, match="conditioners"):
        check_recipe(preset, {"conditioners": narrower})
    for edit in ({"d_model": 1}, {"no_such_argument": 1}, {"type": None}):
        recorded = copy.deepcopy(recipe)
        recorded["model"].update(edit)
        if edit == {"type": None}:
            del recorded["model"]["type"]
        with pytest.raises(ValueError, match="model"):
            check_recipe(preset, recorded)

    # `reconstruct:` is a `type:` slot: a reconstructor takes its own arguments from the config, and only those.
    solve = load(SampleConfig, "sample", ["--reconstruct.type", "positions_ik", "--reconstruct.learning_rate", "0.2"])
    assert RECONSTRUCTORS.build(solve.reconstruct).learning_rate == 0.2
    assert recipe_of(load(SampleConfig, "sample", ["--reconstruct.type", "fk"]))["reconstruct"] == "fk"
    assert recipe_of(load(SampleConfig, "sample"))["reconstruct"] == DEFAULT_RECONSTRUCT
    with pytest.raises(draccus.utils.DecodingError, match="iterations"):
        load(SampleConfig, "sample", ["--reconstruct.iterations", "5"])
