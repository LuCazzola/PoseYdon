"""Name -> class registries, and the typed config of every registered class.

Every config slot that makes an object names a registered class by ``type:``
and passes the rest of the entry as its arguments::

    prepare:
      - {type: put_on_ground, mode: mesh}

An entry that sets no argument may be the bare name (``conditioners: [topology, tpose]``).

Each slot has its own registry (`PREPARE`, `REDUCE`, `WINDOWS`, `MODELS`, ...),
so short names only have to be unique within one. The schema of an entry is the
class's own constructor: `Registry.Config` is the draccus choice type a config
field is annotated with, and each name decodes to a frozen dataclass generated
from that class's signature, so an unknown key or a wrongly typed value fails
when the config is read rather than when the object is built. A user's own
class joins by registering itself and being imported first, which a config asks
for with ``custom_imports: [my_package.my_module]`` (`import_custom`).
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import importlib
import inspect
import typing
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Generic, TypeVar

import draccus
from draccus.parsers.decoding import decode_choice_class

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str, supplied: tuple[str, ...] = ()) -> None:
        """``supplied`` names constructor arguments the caller passes at build time
        (a model's ``feature_dim``), which a config therefore does not carry."""
        self.kind = kind
        self.supplied = supplied
        self._items: dict[str, type[T]] = {}
        self._configs: dict[str, type] = {}
        self.Config = _choice_base(self)

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorate(cls: type[T]) -> type[T]:
            if name in self._items:
                raise ValueError(f"{self.kind} `{name}` is already registered")
            self._items[name] = cls
            return cls

        return decorate

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError:
            close = difflib.get_close_matches(name, self.names(), n=1)
            hint = f", did you mean `{close[0]}`?" if close else ""
            raise KeyError(
                f"unknown {self.kind} `{name}`{hint}. Available: {', '.join(self.names())}"
            ) from None

    def name_of(self, cls: type) -> str:
        """The name ``cls`` is registered under."""
        for name, item in self._items.items():
            if item is cls:
                return name
        raise KeyError(f"{cls.__name__} is not a registered {self.kind}")

    def config_class(self, name: str) -> type:
        """The frozen dataclass ``{type: name, ...}`` decodes to: one field per
        constructor argument the config sets, typed and defaulted as the constructor is."""
        if name not in self._configs:
            self._configs[name] = _config_class(self, name, self.get(name))
        return self._configs[name]

    def build(self, entry: Any, **extra: Any) -> T:
        """The object a config entry describes, then ``extra`` (what the caller
        supplies, such as a model's input width). The entry is a decoded config,
        a mapping whose ``type`` picks the class, or a bare name."""
        if isinstance(entry, self.Config):
            return entry.build(**extra)
        if isinstance(entry, str):
            entry = {"type": entry}
        entry = dict(entry)
        if "type" not in entry:
            raise KeyError(f"a {self.kind} entry needs a `type:` naming one of: {', '.join(self.names())}")
        kwargs = {k: v for k, v in entry.items() if k != "type"}
        return self.get(str(entry["type"]))(**kwargs, **extra)

    def build_all(self, entries: Iterable[Any] | None) -> list[T]:
        return [self.build(entry) for entry in entries or ()]

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)


def entry_of(config: Any) -> dict:
    """A decoded entry as the plain ``{type: ..., **arguments}`` mapping it was read from."""
    if isinstance(config, Mapping):
        return dict(config)
    if isinstance(config, str):
        return {"type": config}
    return draccus.encode(config, type(config).__mro__[1])


def _choice_base(registry: Registry) -> type:
    """A draccus choice type whose choices are ``registry``'s classes. The protocol's
    methods sit on this class itself: draccus treats a class as a choice type only when
    no parent of it already is one."""

    def get_choice_name(cls, subcls: type) -> str:
        for name, config in registry._configs.items():
            if config is subcls:
                return name
        raise ValueError(f"{subcls} is not a {registry.kind} config")

    def build(self, **extra: Any):
        kwargs = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return self.__component__(**kwargs, **extra)

    base = type(
        f"{registry.kind.title().replace(' ', '').replace('-', '')}Config",
        (),
        {
            "__doc__": f"A {registry.kind} entry: ``type:`` names one, the other keys are its arguments.",
            "__component__": None,
            "get_choice_class": classmethod(lambda cls, name: registry.config_class(name)),
            "get_known_choices": classmethod(
                lambda cls: {name: registry.config_class(name) for name in registry.names()}
            ),
            "get_choice_name": classmethod(get_choice_name),
            "default_choice_name": classmethod(lambda cls: None),
            "type": property(lambda self: get_choice_name(type(self), type(self))),
            "build": build,
        },
    )

    def decode(cls: type, raw: Any, path: Any) -> Any:
        return decode_choice_class(cls, {"type": raw} if isinstance(raw, str) else raw, path)

    draccus.decode.register(base, decode, include_subclasses=True)
    return base


def _config_class(registry: Registry, name: str, cls: type) -> type:
    hints = typing.get_type_hints(cls if dataclasses.is_dataclass(cls) else cls.__init__)
    fields = []
    for param in inspect.signature(cls).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or param.name in registry.supplied:
            continue
        kind = hints.get(param.name, Any)
        if param.default is param.empty:
            fields.append((param.name, kind))
        else:
            default = param.default
            fields.append((param.name, kind, dataclasses.field(default_factory=lambda d=default: copy.deepcopy(d))))
    config = dataclasses.make_dataclass(
        f"{cls.__name__}Config", fields, bases=(registry.Config,), frozen=True, kw_only=True,
        namespace={"__component__": cls, "__module__": cls.__module__},
    )
    return config


def import_custom(modules: Iterable[str] | None) -> None:
    """Import a config's ``custom_imports``, so the classes they register are
    known before anything is built. A module that fails to import is an error:
    a silently missing registration would surface later as an unknown name."""
    for module in modules or ():
        importlib.import_module(str(module))
