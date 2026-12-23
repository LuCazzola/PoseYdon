"""Composable loss terms."""

from poseydon.losses import footskate as _footskate  # noqa: F401 - imported to register its terms in LOSSES
from poseydon.losses import geodesic as _geodesic  # noqa: F401 - imported to register its terms in LOSSES
from poseydon.losses import kl as _kl  # noqa: F401 - imported to register its terms in LOSSES
from poseydon.losses import simple as _simple  # noqa: F401 - imported to register its terms in LOSSES
from poseydon.losses.base import LOSSES, NORM_STATS, LossTerm
from poseydon.losses.geodesic import GeodesicLoss
from poseydon.losses.simple import SimpleLoss

__all__ = ["LOSSES", "NORM_STATS", "GeodesicLoss", "LossTerm", "SimpleLoss"]
