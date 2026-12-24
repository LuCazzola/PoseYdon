"""How to turn generated features back into a skeleton.

The representation carries rotations AND positions, and a generated clip need not keep them consistent. So
the caller picks the reconstruction:

``fk``            the rotations through forward kinematics: rigid, exact, no solver.
``positions``     the positions as predicted: bones stretch, and a BVH cannot hold the result.
``positions_ik``  the positions fitted onto a rigid skeleton by inverse kinematics: rigid, close, approximate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from poseydon.core.animation import RigidBodyAnimation
from poseydon.core.registry import Registry
from poseydon.core.spec import FeatureSpec
from poseydon.features.recover import features_to_anim, positions_from_features


class Reconstructor(ABC):
    """Features plus a skeleton to joint positions, and where possible an RigidBodyAnimation."""

    name: ClassVar[str]
    #: Whether this path can produce rotations, and therefore a BVH.
    produces_rotations: ClassVar[bool] = True

    @abstractmethod
    def positions(self, features: np.ndarray, spec: FeatureSpec, template: RigidBodyAnimation) -> np.ndarray:
        """``(F, J, 3)`` global joint positions."""

    def anim(self, features: np.ndarray, spec: FeatureSpec, template: RigidBodyAnimation) -> RigidBodyAnimation:
        raise NotImplementedError(
            f"`{self.name}` does not produce rotations, so it cannot be written as BVH. "
            "Use `fk` or `positions_ik` if you need one."
        )


RECONSTRUCTORS: Registry[Reconstructor] = Registry("reconstructor", base=Reconstructor)


@RECONSTRUCTORS.register("fk")
class ForwardKinematics(Reconstructor):
    """Rotations only. Rigid, exact, free."""

    name = "fk"

    def positions(self, features, spec, template) -> np.ndarray:
        return self.anim(features, spec, template).global_positions()

    def anim(self, features, spec, template) -> RigidBodyAnimation:
        return features_to_anim(features, spec, template)


@RECONSTRUCTORS.register("positions")
class RawPositions(Reconstructor):
    """Predicted positions, unmodified. Bone lengths are not enforced."""

    name = "positions"
    produces_rotations = False

    def positions(self, features, spec, template) -> np.ndarray:
        return positions_from_features(features, spec)


@RECONSTRUCTORS.register("positions_ik")
class SolvedPositions(Reconstructor):
    """Predicted positions, fitted back onto a rigid skeleton."""

    name = "positions_ik"

    def __init__(
        self,
        iterations: int = 150,
        learning_rate: float = 0.1,
        smoothness: float = 0.05,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.smoothness = smoothness

    def positions(self, features, spec, template) -> np.ndarray:
        return self._solve(features, spec, template)[1]

    def anim(self, features, spec, template) -> RigidBodyAnimation:
        quaternions, _, root = self._solve(features, spec, template)
        return RigidBodyAnimation.from_root_motion(
            rotations=quaternions,
            root_pos=root.astype(np.float64),
            offsets=template.offsets,
            parents=template.parents,
            names=template.names,
            fps=template.fps,
        )

    def _solve(self, features, spec, template):
        import torch

        from poseydon.core.rotations import matrix_to_quat
        from poseydon.core.torch_kinematics import forward_kinematics
        from poseydon.solvers import IK_TERMS, GradientIK, SolverSkeleton

        targets = torch.tensor(positions_from_features(features, spec), dtype=torch.float32)
        skeleton = SolverSkeleton(
            parents=torch.from_numpy(template.parents.astype("int64")),
            offsets=torch.from_numpy(template.offsets).float(),
        )
        terms = [(1.0, IK_TERMS.get("position")())]
        if self.smoothness > 0:
            terms.append((self.smoothness, IK_TERMS.get("smoothness")()))

        rotations = GradientIK(
            terms=terms, iterations=self.iterations, learning_rate=self.learning_rate
        ).solve(targets, skeleton)
        solved = forward_kinematics(
            rotations, targets[:, 0], skeleton.offsets, skeleton.parents
        )
        return matrix_to_quat(rotations.numpy()), solved.numpy(), targets[:, 0].numpy()


def reconstruct(
    entry: Any, features: np.ndarray, spec: FeatureSpec, template: RigidBodyAnimation
) -> tuple[np.ndarray, RigidBodyAnimation | None]:
    """Reconstruct with ``entry`` (a name, a ``{type: ..., **arguments}`` mapping or a decoded
    ``reconstruct:`` config), returning positions and an RigidBodyAnimation where one exists."""
    reconstructor = RECONSTRUCTORS.build(entry)
    positions = reconstructor.positions(features, spec, template)
    anim = reconstructor.anim(features, spec, template) if reconstructor.produces_rotations else None
    return positions, anim
