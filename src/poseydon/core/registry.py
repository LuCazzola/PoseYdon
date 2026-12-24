"""Name -> class registries, and the typed config of every class.

Every config slot that makes an object names a class by ``type:``; the other keys are its arguments, and an entry
that sets none may be the bare name. Each slot has its own registry, so a short name is unique within one slot only.
`Registry.Config` is the draccus choice type of a config field: each name decodes to a frozen dataclass made from the
constructor of its class, so a wrong key fails when the config is read.

A user's class registers itself, and a YAML config imports it with ``custom_imports`` (`import_custom`). Code makes an
entry with `configure`, which needs no registration: the class is then recorded as ``module:Class``.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import importlib
import inspect
import sys
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import draccus
import yaml
from draccus.parsers.decoding import decode_choice_class

T = TypeVar("T")


@dataclass(frozen=True, eq=False)
class Configured:
    """What `configure` gives; a config slot turns it into its typed entry (`Registry.entry`)."""

    component: type
    arguments: dict


def configure(component: type, /, **arguments: Any) -> Configured:
    """An entry in code: a class, your own or the library's, with its arguments. The class needs no registration."""
    if not isinstance(component, type):
        raise TypeError(
            "`configure` takes a class and its arguments, not a finished object: `configure(AnyTop, d_model=32)`"
        )
    return Configured(component, arguments)


class Registry(Generic[T]):
    def __init__(self, kind: str, supplied: tuple[str, ...] = (), base: type | None = None) -> None:
        """``supplied`` names constructor arguments the caller passes at build time
        (a model's ``feature_dim``), which a config therefore does not carry. ``base`` is the class
        every component extends; without one, a class must be registered to be named."""
        self.kind = kind
        self.supplied = supplied
        self.base = base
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
        """The class registered as ``name``, or the one ``module:Class`` names in a module that is already imported."""
        if name in self._items:
            return self._items[name]
        if self.base is not None and isinstance(name, str) and ":" in name:
            return self._own(name)
        close = difflib.get_close_matches(name, self.names(), n=1)
        hint = f", did you mean `{close[0]}`?" if close else ""
        raise KeyError(f"unknown {self.kind} `{name}`{hint}. Available: {', '.join(self.names())}")

    def name_of(self, cls: type) -> str:
        """The name a config records ``cls`` under: the registered one, else ``module:Class``."""
        for name, item in self._items.items():
            if item is cls:
                return name
        if self.base is None:
            raise TypeError(f"`{cls.__name__}`: {_a(self.kind)} of your own must be registered")
        if not issubclass(cls, self.base):
            raise TypeError(f"`{cls.__name__}` is no {self.kind}: it must extend `{self.base.__name__}`")
        if inspect.isabstract(cls):
            raise TypeError(f"`{cls.__name__}` is abstract: give a class that implements it")
        if "__init_subclass__" in vars(self.base):
            # Such a base registers each subclass that has a `name` of its own, so the class must have one.
            raise TypeError(
                f"`{cls.__name__}`: what {_a(self.kind)} makes is stored under its name, "
                "so give the class a `name` of its own"
            )
        name = f"{cls.__module__}:{cls.__qualname__}"
        try:
            found = self.get(name)
        except LookupError:
            found = None
        if found is not cls:
            raise TypeError(
                f"define `{cls.__name__}` at the top level of a module, under its own name: "
                "a checkpoint records it as `module:Class`"
            )
        return name

    def config_class(self, name: str) -> type:
        """The frozen dataclass ``{type: name, ...}`` decodes to: one field per
        constructor argument the config sets, typed and defaulted as the constructor is."""
        return self._typed(name, self.get(name))

    def entry(self, value: Any) -> Any:
        """The typed entry of anything a config slot takes: an entry, a name, a mapping with ``type``, or what
        `configure` gives. Anything else, a finished object included, is a `TypeError`."""
        if isinstance(value, self.Config):
            return value
        if isinstance(value, Configured):
            return self._entry_of_class(value.component, value.arguments)
        if isinstance(value, str):
            return draccus.decode(self.Config, value)
        if isinstance(value, Mapping):
            return draccus.decode(self.Config, dict(value))
        raise self._refusal(value)

    def build(self, entry: Any, **extra: Any) -> T:
        """The object a config entry describes, then ``extra`` (what the caller
        supplies, such as a model's input width). The entry is a decoded config,
        a mapping whose ``type`` picks the class, a bare name, or what `configure` gives."""
        if isinstance(entry, Configured):
            entry = self.entry(entry)
        if isinstance(entry, self.Config):
            return entry.build(**extra)
        if isinstance(entry, str):
            entry = {"type": entry}
        if not isinstance(entry, Mapping):
            raise self._refusal(entry)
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

    def _own(self, name: str) -> type[T]:
        """The class ``module:Class`` names. It imports nothing: a name comes from a checkpoint, which is data."""
        module, _, path = name.partition(":")
        found: Any = sys.modules.get(module)
        if found is None:
            raise LookupError(f"{self.kind} `{name}` is a class of your own: import the module `{module}` first")
        for number, part in enumerate(path.split(".")):
            # `vars`, not `getattr`: a package's lazy `__getattr__` would import something.
            found = vars(found).get(part) if number == 0 or isinstance(found, type) else None
        if isinstance(found, type) and issubclass(found, self.base):
            return found
        if module == "__main__":
            raise LookupError(
                f"{self.kind} `{name}` was defined in the script that made the record: put it in a module of its own, "
                "import that module in both programs, and make the record again"
            )
        raise LookupError(f"the module `{module}` is imported, and has no {self.kind} `{path}`")

    def _typed(self, name: str, cls: type) -> type:
        """The entry class of ``cls``, made again when another class now has ``name`` (a notebook cell run twice)."""
        config = self._configs.get(name)
        if config is None or config.__component__ is not cls:
            config = self._configs[name] = _config_class(self, name, cls)
        return config

    def _entry_of_class(self, cls: type, arguments: dict) -> Any:
        """``cls`` with ``arguments`` as the entry a YAML file would give: equal, and refused for the same types."""
        config = self._typed(self.name_of(cls), cls)
        fields = {f.name: f for f in dataclasses.fields(config)}
        takes = f"it takes {', '.join(f'`{name}`' for name in fields) or 'none'}"
        if any(p.kind is p.VAR_KEYWORD for p in inspect.signature(cls).parameters.values()):
            takes += ". Name each argument in the constructor, not in `**kwargs`: the recipe records them"
        for name in arguments:
            if name in self.supplied:
                raise TypeError(f"`{cls.__name__}`: the caller gives `{name}`, so leave it out; {takes}")
            if name not in fields:
                raise TypeError(f"`{cls.__name__}` has no argument `{name}`; {takes}")
        missing = [name for name, f in fields.items() if name not in arguments
                   and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        if missing:
            raise TypeError(f"`{cls.__name__}` needs {', '.join(f'`{name}`' for name in missing)}; {takes}")
        try:
            raw = draccus.encode(config(**arguments), self.Config)
            yaml.safe_dump(raw)
        except Exception as error:
            raise TypeError(
                f"`{cls.__name__}`: the recipe records the arguments, so each is a number, a string, a list or a "
                f"mapping (give a path as a string): {error}"
            ) from error
        return draccus.decode(config, {key: value for key, value in raw.items() if key != "type"})

    def _refusal(self, value: Any) -> TypeError:
        """Why ``value`` is no entry of this registry."""
        forms = f"{_a(self.kind)} is given as a name, a mapping with `type`, or `configure(Class, ...)`"
        if value is None:
            return TypeError(f"{forms}, not as None")
        if isinstance(value, type):
            return TypeError(f"{forms}: write `configure({value.__name__})`")
        other = getattr(type(value), "__registry__", None)
        if isinstance(other, Registry):
            return TypeError(f"{forms}, and this is {_a(other.kind)}")
        return TypeError(f"{forms}, not as a finished `{type(value).__name__}` object")


def _a(kind: str) -> str:
    return f"{'an' if kind[0] in 'aeiou' else 'a'} {kind}"


def entry_of(config: Any) -> dict:
    """A decoded entry as the plain ``{type: ..., **arguments}`` mapping it was read from."""
    if isinstance(config, Configured):
        raise TypeError(f"`configure({config.component.__name__}, ...)` is no entry yet: `Registry.entry` makes it one")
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
        # The base class has no name of its own, and draccus relies on the error.
        if "__entry_name__" not in subcls.__dict__:
            raise ValueError(f"{subcls} is not a {registry.kind} config")
        return subcls.__dict__["__entry_name__"]

    def build(self, **extra: Any):
        kwargs = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return self.__component__(**kwargs, **extra)

    base = type(
        f"{registry.kind.title().replace(' ', '').replace('-', '')}Config",
        (),
        {
            "__doc__": f"A {registry.kind} entry: ``type:`` names one, the other keys are its arguments.",
            "__component__": None,
            "__registry__": registry,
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
    try:
        hints = typing.get_type_hints(cls if dataclasses.is_dataclass(cls) else cls.__init__)
    except NameError:
        # A class of the user's own can name types it imports under `TYPE_CHECKING` only: its arguments go unchecked.
        hints = {}
    factories = {f.name: f.default_factory for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else {}
    fields = []
    for param in inspect.signature(cls).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or param.name in registry.supplied:
            continue
        if param.name in ("type", "build") and name not in registry:
            raise TypeError(f"`{cls.__name__}`: rename its argument `{param.name}`, which the config entry itself uses")
        kind = hints.get(param.name, Any)
        if param.default is param.empty:
            fields.append((param.name, kind))
        elif repr(param.default) == "<factory>":
            # The signature of a dataclass shows this marker, not the default, for a field with a `default_factory`.
            fields.append((param.name, kind, dataclasses.field(default_factory=factories[param.name])))
        else:
            default = param.default
            fields.append((param.name, kind, dataclasses.field(default_factory=lambda d=default: copy.deepcopy(d))))
    return dataclasses.make_dataclass(
        f"{cls.__name__}Config", fields, bases=(registry.Config,), frozen=True, kw_only=True,
        namespace={"__component__": cls, "__entry_name__": name, "__module__": cls.__module__},
    )


def import_custom(modules: Iterable[str] | None) -> None:
    """Import a config's ``custom_imports``, so the classes they register are
    known before anything is built. A module that fails to import is an error:
    a silently missing registration would surface later as an unknown name."""
    for module in modules or ():
        importlib.import_module(str(module))
