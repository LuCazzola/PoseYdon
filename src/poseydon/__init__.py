__all__ = [
    "MotionPipeline",
    "Rig",
    "api",
    "augment",
    "build",
    "cli",
    "conditioners",
    "config",
    "configure",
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
    "pipeline",
    "process",
    "rig",
    "sampling",
    "solvers",
    "training",
]


def __getattr__(name: str):
    """`Rig`, `MotionPipeline` and `configure`, imported when first asked for, so `import poseydon` stays fast."""
    if name == "Rig":
        from poseydon.rig import Rig
        return Rig
    if name == "MotionPipeline":
        from poseydon.pipeline import MotionPipeline
        return MotionPipeline
    if name == "configure":
        from poseydon.core.registry import configure
        return configure
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
