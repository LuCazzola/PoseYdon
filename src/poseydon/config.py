"""The typed configs every entry point reads, and how they are loaded.

A config is a YAML file under ``configs/`` decoded into these dataclasses with draccus: an unknown key, a wrong
type or an unknown ``type:`` fails when the file is read. A slot that builds an object is annotated with its
registry's `Registry.Config`. The same dataclasses are made in Python, with `configure` for a slot
(`poseydon.core.registry`). A file includes its parts (``data: !include data/truebones.yaml``), and the command
line changes them, in this order:

- ``--data unimate`` replaces a whole block with ``configs/data/unimate.yaml``;
- ``--model.type anytop`` starts that block afresh as the new type, with none of the old type's arguments;
- ``--data.loader.batch_size 32`` sets one value, read as YAML (``[a, b]``, ``null``).
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import numbers
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import draccus
import yaml
from draccus import cfgparsing

from poseydon.augment.base import AUGMENTATIONS
from poseydon.build.clips import CLIP_OPS
from poseydon.build.corpus import CORPORA
from poseydon.build.names import JOINT_NAMES
from poseydon.build.prepare import PREPARE
from poseydon.build.sources import SOURCES
from poseydon.conditioners.base import CONDITIONERS
from poseydon.core.registry import Registry, import_custom
from poseydon.data.normalize import BlockPolicy
from poseydon.data.window import WINDOWS
from poseydon.features.reconstruct import RECONSTRUCTORS
from poseydon.features.reduce import REDUCE
from poseydon.losses.base import LOSSES
from poseydon.models.base import MODELS
from poseydon.ops.base import OPERATIONS
from poseydon.process.base import PROCESSES
from poseydon.sampling.base import SAMPLERS

C = TypeVar("C")


def _configs() -> Path:
    """The working folder's ``configs/``, else the copy an installed wheel carries."""
    here, packaged = Path("configs"), Path(__file__).parent / "configs"
    return packaged if not here.is_dir() and packaged.is_dir() else here


CONFIGS = _configs()


class _Slot(NamedTuple):
    registry: Registry
    many: bool
    optional: bool


@functools.cache
def _slots(cls: type) -> dict[str, _Slot]:
    """The fields of ``cls`` typed ``X.Config``, ``X.Config | None`` or ``list[X.Config]``, with their registry."""
    slots = {}
    for name, kind in typing.get_type_hints(cls).items():
        many = typing.get_origin(kind) is list
        choices = typing.get_args(kind) or (kind,)
        registries = [c.__registry__ for c in choices if hasattr(c, "__registry__")]
        if registries:
            slots[name] = _Slot(registries[0], many, type(None) in choices)
    return slots


class _Slots:
    """A config with slots. What is given for one, at any time, becomes its typed entry or raises `TypeError`."""

    def __setattr__(self, name: str, value: Any) -> None:
        slot = _slots(type(self)).get(name)
        if slot is not None and not (value is None and slot.optional):
            where = f"{type(self).__name__}.{name}"
            if not slot.many:
                value = _entry(slot.registry, value, where)
            elif isinstance(value, (list, tuple)):
                value = [_entry(slot.registry, item, f"{where}[{i}]") for i, item in enumerate(value)]
            else:
                raise TypeError(f"{where}: a list is expected, not {value!r}")
        super().__setattr__(name, value)

    def check(self) -> None:
        """Type or refuse what was put into a slot's list in place, here and in the configs this one holds."""
        for name in _slots(type(self)):
            setattr(self, name, getattr(self, name))
        for one in dataclasses.fields(self):
            value = getattr(self, one.name)
            if isinstance(value, _Slots):
                value.check()


def _entry(registry: Registry, value: Any, where: str) -> Any:
    try:
        return registry.entry(value)
    except Exception as error:
        raise TypeError(f"{where}: {error}") from error


def _losses(losses: Any) -> dict[str, float]:
    """``losses`` with each class under the name a recipe records it by."""
    shown = "give a name or a loss class with its weight, such as `{\"simple\": 1.0, MyLoss: 0.5}`"
    if not isinstance(losses, Mapping):
        raise TypeError(f"{shown}, not {losses!r}")
    weights: dict[str, float] = {}
    for key, weight in losses.items():
        if not isinstance(key, (str, type)):
            raise TypeError(f"{shown}, not a finished `{type(key).__name__}` object")
        if not isinstance(weight, numbers.Real):
            raise TypeError(f"{shown}: the weight of `{getattr(key, '__name__', key)}` is no number: {weight!r}")
        name = key if isinstance(key, str) else LOSSES.name_of(key)
        if isinstance(key, type):
            needs = [p.name for p in inspect.signature(key).parameters.values()
                     if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            if needs:
                raise TypeError(f"`{key.__name__}` needs {', '.join(f'`{n}`' for n in needs)}: "
                                "a loss in a config takes no arguments, so give each a default")
        if name in weights:
            raise TypeError(f"two keys give the loss `{name}`")
        weights[name] = float(weight)
    return weights


@dataclass(kw_only=True)
class Paths:
    #: vendor files, never edited: raw/source/<Rig>/
    raw: str
    #: the prepared corpus: clips/<Rig>/, rigs/<Rig>/
    root: str
    #: one directory per rig: manifest.yaml + its built files
    rigs: str
    #: one row per trainable clip
    index: str


@dataclass(kw_only=True)
class Contact:
    max_height: float
    max_speed: float


@dataclass(kw_only=True)
class Labels(_Slots):
    joint_names: JOINT_NAMES.Config
    contact: Contact | None = None


@dataclass(kw_only=True)
class Blacklist:
    skeletons: list[str] = field(default_factory=list)
    clips: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class Filter:
    blacklist: Blacklist = field(default_factory=Blacklist)


@dataclass(kw_only=True)
class Loader(_Slots):
    batch_size: int
    num_workers: int
    balanced: bool = True
    window: WINDOWS.Config


@dataclass(kw_only=True)
class DataConfig(_Slots):
    """A dataset from raw file to training sample: ``configs/data/<name>.yaml``."""

    custom_imports: list[str] = field(default_factory=list)
    paths: Paths
    source: SOURCES.Config
    prepare: list[PREPARE.Config]
    clips: list[CLIP_OPS.Config] = field(default_factory=list)
    reduce: list[REDUCE.Config] = field(default_factory=list)
    labels: Labels
    corpus: CORPORA.Config = field(default_factory=lambda: CORPORA.entry("per_rig_directory"))
    filter: Filter = field(default_factory=Filter)
    #: A preparation reads none; training and sampling need it.
    loader: Loader | None = None


@dataclass(kw_only=True)
class FeaturesConfig:
    """The model's view of a clip: ``configs/features/<name>.yaml``."""

    blocks: list[str]
    normalize: list[BlockPolicy]


@dataclass(kw_only=True)
class CorpusConfig(_Slots):
    """What the corpus build reads: ``configs/build.yaml``."""

    custom_imports: list[str] = field(default_factory=list)
    data: DataConfig
    features: FeaturesConfig


@dataclass(kw_only=True)
class RunConfig(CorpusConfig):
    """What both training and sampling build a model and its dataset from."""

    seed: int = 0
    model: MODELS.Config
    process: PROCESSES.Config
    conditioners: list[CONDITIONERS.Config] = field(default_factory=list)
    augmentations: list[AUGMENTATIONS.Config] = field(default_factory=list)

    def check(self) -> None:
        super().check()
        if self.data.loader is None:
            raise ValueError(f"{type(self).__name__}.data.loader: training and sampling need a `Loader`")


@dataclass(kw_only=True)
class Trainer:
    max_steps: int
    accelerator: str = "auto"
    devices: int = 1
    precision: str = "32-true"
    log_every_n_steps: int = 50
    gradient_clip_val: float | None = None


@dataclass(kw_only=True)
class Optimizer:
    learning_rate: float
    weight_decay: float = 0.0


@dataclass(kw_only=True)
class ClipRef:
    rig: str
    action: str


@dataclass(kw_only=True)
class ValidationPair:
    content: ClipRef
    target: str


@dataclass(kw_only=True)
class Validation:
    every_n_steps: int = 25_000
    run_at_start: bool = True
    guidance_scales: list[float] | None = None
    pairs: list[ValidationPair] = field(default_factory=list)


@dataclass(kw_only=True)
class TrainConfig(RunConfig):
    """``configs/train.yaml``."""

    trainer: Trainer
    losses: dict[str, float] = field(default_factory=dict)
    optimizer: Optimizer
    validation: Validation | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "losses":
            try:
                value = _losses(value)
            except TypeError as error:
                raise TypeError(f"{type(self).__name__}.losses: {error}") from error
        super().__setattr__(name, value)

    def check(self) -> None:
        super().check()
        self.losses = dict(self.losses)


@dataclass(kw_only=True)
class SampleConfig(RunConfig):
    """``configs/sample.yaml``: also what `poseydon retarget` reads."""

    operation: OPERATIONS.Config
    sampler: SAMPLERS.Config
    reconstruct: RECONSTRUCTORS.Config | None = None
    skeleton: str | None = None
    n_frames: int = 40
    n_samples: int = 2


def load(schema: type[C], name: str | Path, args: Sequence[str] = (), configs: Path = CONFIGS) -> C:
    """``configs/<name>.yaml`` (or the file ``name``) as ``schema``, changed by ``args``.

    The ``custom_imports`` it names are imported before it is decoded, so their classes can be
    named by ``type:``.
    """
    configs = Path(configs)
    raw = _read(_file(configs, name))
    raw = override(raw, args, configs)
    for block in (raw, raw.get("data")):
        if isinstance(block, dict):
            # `--custom_imports my.module`
            if isinstance(block.get("custom_imports"), str):
                block["custom_imports"] = [block["custom_imports"]]
            import_custom(block.get("custom_imports"))
    config = draccus.decode(schema, raw)
    # Here, not in a `__post_init__`, whose message draccus hides.
    if isinstance(config, _Slots):
        config.check()
    return config


def load_data(name: str, args: Sequence[str] = (), configs: Path = CONFIGS) -> DataConfig:
    """The dataset ``configs/data/<name>.yaml``, as `configs/build.yaml` composes it."""
    return load(CorpusConfig, "build", ["--data", name, *args], configs).data


def to_dict(config: Any) -> dict:
    """A decoded config as the plain mapping it encodes to, ``type:`` keys included."""
    return draccus.encode(config)


def to_yaml(config: Any) -> str:
    return yaml.safe_dump(to_dict(config), sort_keys=False)


def override(raw: dict, args: Sequence[str], configs: Path = CONFIGS) -> dict:
    """``raw`` with ``args`` applied (`load`'s module docstring has the three kinds)."""
    pairs = _pairs(args)
    for keys, value in pairs:
        if len(keys) == 1 and (configs / keys[0]).is_dir() and not _group_file(configs, keys[0], value):
            names = sorted(p.stem for p in (configs / keys[0]).glob("*.yaml"))
            raise FileNotFoundError(f"--{keys[0]} {value}: no such file; one of {names} or a .yaml path")
    groups = [(k, v) for k, v in pairs if len(k) == 1 and _group_file(configs, k[0], v)]
    switches = [(k, v) for k, v in pairs if len(k) > 1 and k[-1] == "type"]
    values = [(k, v) for k, v in pairs if (k, v) not in groups and (k, v) not in switches]
    for keys, value in groups:
        raw[keys[0]] = _read(_group_file(configs, keys[0], value))
    for keys, value in list(switches):
        node, kind = _node(raw, keys[:-1]), yaml.safe_load(value)
        if node.get("type") == kind:
            continue
        node.clear()
        if len(keys) == 2 and (configs / keys[0]).is_dir():
            # `--model.type anytop` is `--model anytop`'s file, not the bare constructor defaults
            presets = [p for p in sorted((configs / keys[0]).glob("*.yaml")) if (_read(p) or {}).get("type") == kind]
            if len(presets) > 1:
                raise ValueError(f"--{keys[0]}.type {value}: several files have that type, "
                                 f"pick one with --{keys[0]} {{{','.join(p.stem for p in presets)}}}")
            if presets:
                raw[keys[0]] = _read(presets[0])
                switches.remove((keys, value))
    for keys, value in switches + values:
        _node(raw, keys[:-1])[keys[-1]] = yaml.safe_load(value)
    return raw


def _pairs(args: Sequence[str]) -> list[tuple[tuple[str, ...], str]]:
    pairs, args = [], list(args)
    while args:
        arg = args.pop(0)
        if not arg.startswith("--"):
            raise ValueError(f"expected `--key value` or `--key=value`, got `{arg}`")
        key, eq, value = arg[2:].partition("=")
        if not eq:
            if not args:
                raise ValueError(f"`{arg}` has no value")
            value = args.pop(0)
        pairs.append((tuple(key.split(".")), value))
    return pairs


def _node(raw: dict, keys: Sequence[str]) -> dict:
    for key in keys:
        if not isinstance(raw.get(key), dict):
            raw[key] = {}
        raw = raw[key]
    return raw


def _group_file(configs: Path, group: str, value: str) -> Path | None:
    for path in (Path(value), configs / group / f"{value}.yaml"):
        if path.suffix in (".yaml", ".yml") and path.is_file():
            return path
    return None


def _file(configs: Path, name: str | Path) -> Path:
    path = Path(name)
    return path if path.suffix in (".yaml", ".yml") else configs / f"{name}.yaml"


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return cfgparsing.load_config(f, file=path) or {}
