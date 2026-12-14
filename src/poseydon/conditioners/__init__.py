"""Declared conditioning."""

from poseydon.conditioners import skeleton as _skeleton  # noqa: F401 - imported to register its conditioners in CONDITIONERS
from poseydon.conditioners.base import CONDITIONERS, Conditioner

__all__ = ["CONDITIONERS", "Conditioner"]
