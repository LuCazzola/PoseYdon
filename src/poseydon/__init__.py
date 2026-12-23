__all__ = [
    "Rig",
    "api",
    "augment",
    "build",
    "cli",
    "conditioners",
    "config",
    "core",
    "data",
    "export",
    "features",
    "ingest",
    "io",
    "judge",
    "losses",
    "models",
    "ops",
    "process",
    "rig",
    "sampling",
    "solvers",
    "training",
]


def __getattr__(name: str):
    """`Rig`, imported when it is first asked for, so `import poseydon` stays fast."""
    if name == "Rig":
        from poseydon.rig import Rig
        return Rig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
