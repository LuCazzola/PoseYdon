"""Foot sliding penalty."""

from __future__ import annotations

from typing import Any

import torch

from poseydon.core.batch import MotionBatch
from poseydon.core.spec import Block
from poseydon.losses.base import LOSSES, LossTerm, masked_mean, raw_block


@LOSSES.register("footskate")
class FootSkateLoss(LossTerm):
    """Penalize movement of joints the target marks as in contact.

    Both blocks are read raw. The penalty is then a real displacement, not one in units of each channel's standard deviation.
    The 0.5 threshold on the contact flag then holds whatever `normalize:` declares: z-scored, the flag of a mostly-planted
    foot would fall below 0.5, and the term would silently read zero.
    """

    name = "footskate"
    needs = (Block("ric_pos", space="raw"), Block("foot_contact", space="raw"))

    def __call__(
        self,
        x0_hat: torch.Tensor,
        x0: torch.Tensor,
        batch: MotionBatch,
        aux: dict[str, Any],
    ) -> torch.Tensor:
        predicted = raw_block(batch, x0_hat, "ric_pos")
        contact = raw_block(batch, x0, "foot_contact")

        # Contact is a flag on a frame; a slide is movement between two of them.
        velocity = predicted[..., 1:] - predicted[..., :-1]
        planted = (contact[..., :-1] > 0.5).to(velocity.dtype)

        frames = batch.masks.frames[:, None, None, :]
        valid = (frames[..., 1:] & frames[..., :-1]).to(velocity.dtype)
        joints = batch.masks.joints[:, :, None, None].to(velocity.dtype)

        return masked_mean(velocity.pow(2).sum(dim=2, keepdim=True), planted * valid * joints)
