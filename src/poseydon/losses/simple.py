"""Plain reconstruction loss."""

from __future__ import annotations

from typing import Any

import torch

from poseydon.core.batch import MotionBatch
from poseydon.losses.base import (
    LOSSES,
    LossTerm,
    element_mask,
    masked_mean,
    masked_mean_per_sample,
)


@LOSSES.register("simple")
class SimpleLoss(LossTerm):
    """Masked MSE over the whole feature vector."""

    name = "simple"

    def __call__(
        self,
        x0_hat: torch.Tensor,
        x0: torch.Tensor,
        batch: MotionBatch,
        aux: dict[str, Any],
    ) -> torch.Tensor:
        return masked_mean((x0_hat - x0) ** 2, element_mask(batch))

    def per_sample(
        self,
        x0_hat: torch.Tensor,
        x0: torch.Tensor,
        batch: MotionBatch,
        aux: dict[str, Any],
    ) -> torch.Tensor:
        return masked_mean_per_sample((x0_hat - x0) ** 2, element_mask(batch))

    def per_sample_blocks(
        self,
        x0_hat: torch.Tensor,
        x0: torch.Tensor,
        batch: MotionBatch,
        aux: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        """The same MSE, per feature block, to say WHICH block is hard.

        The blocks SUM to the total, they do not average to it: `simple` is a sum over channels, meaned over the real
        (joint, frame) pairs. Each value is the block's literal contribution, so a wide block may carry more than a narrow one.
        """
        squared = (x0_hat - x0) ** 2
        mask = element_mask(batch)
        return {
            name: masked_mean_per_sample(
                batch.spec.take(squared, name, axis=2), mask
            )
            for name in batch.spec.names
        }
