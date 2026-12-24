"""Conditioners.

A conditioner owns its data path: ``extract`` reads one clip's payload and ``collate`` batches them. It may ship
a default ``encoder``. The model decides how the result is INJECTED, because injection is model-specific.

Only declared conditioners are loaded: a config lists them (``[topology, tpose]``), and an unconditional model
declares none. An entry is a bare name or ``{type: topology, max_path: 3}``, its constructor's arguments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from poseydon.core.registry import Registry


class Conditioner(ABC):
    name: ClassVar[str]

    @abstractmethod
    def extract(self, item: Any) -> Any:
        """Per-clip payload, from a :class:`ClipView`."""

    @classmethod
    @abstractmethod
    def collate(cls, payloads: list[Any], max_joints: int) -> Any:
        """Batch per-clip payloads, padding joints to ``max_joints``. A classmethod: a batch
        is assembled from payloads alone, with no configured instance at hand."""

    def encoder(self, d_model: int):
        """Default module embedding this conditioning, or None."""
        return


CONDITIONERS: Registry[Conditioner] = Registry("conditioner", base=Conditioner)
