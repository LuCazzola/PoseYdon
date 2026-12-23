"""Is a generated clip acceptable? Six questions, each answered by a number, with no reference clip.

A `Judge` measures one thing on a `JudgedClip` and compares it with its threshold; `JUDGES` names them all, and
`judge_clip` asks them of one clip. Every value is in the rig's mean bone length, so one threshold serves every size.
`calibrate` sets a judge's threshold from a corpus's own values, and `read_thresholds` reads the file that holds them.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import ClassVar

import numpy as np
import yaml

from poseydon.build.clips import activity
from poseydon.core.animation import Animation
from poseydon.core.registry import Registry
from poseydon.core.skeleton import resolve
from poseydon.rig import Rig
from poseydon.training.metrics import (
    BONE_TOLERANCE,
    bone_length_drift,
    contact_flags,
    foot_skate,
    mean_bone_length,
)

__all__ = ["JUDGES", "Judge", "JudgedClip", "calibrate", "judge_clip", "read_thresholds", "stands_in_source"]

#: The share of a corpus's own clips, in percent, that a calibrated threshold passes.
PERCENTILE = 99
# In bone lengths, per frame or not: at or under it a value is the precision of numbers and files, not motion.
RESOLUTION = 1e-3

JUDGES: Registry[Judge] = Registry("judge")


@dataclass(frozen=True)
class JudgedClip:
    """One clip as a judge sees it: joint positions in the corpus's prepared space, +Y up with the ground at y=0."""

    #: ``(F, J, 3)``, J the joints of `rig.template`, in its order.
    positions: np.ndarray
    rig: Rig
    #: The rig's mean bone length, the unit of every value.
    bone: float


class Judge(ABC):
    """One question about a clip, answered by a number. Subclasses are frozen dataclasses with one field, `threshold`.

    `unit` is the unit of the value. `fails_below` says that a value under the threshold fails, not one over it."""

    threshold: float
    unit: ClassVar[str] = "bone lengths"
    fails_below: ClassVar[bool] = False

    @abstractmethod
    def value(self, clip: JudgedClip) -> float:
        """What this judge measures on ``clip``, in `unit`."""

    def unmeasured(self, rig: Rig) -> str | None:
        """Why this judge has nothing to measure on ``rig``, or None. It then gives no verdict on the rig's clips."""
        return None

    def passes(self, value: float) -> bool:
        return value >= self.threshold if self.fails_below else value <= self.threshold


def calibrate(judge: Judge, values: Iterable[float | None]) -> dict:
    """The thresholds file's entry for ``judge``, from the value it gave on each clip of a corpus.

    None (a clip that is not finite) is left out. ``measured`` is the value of the corpus at `PERCENTILE`, counted from
    the passing side. Over `RESOLUTION` it gives the threshold, and ``source`` is ``"corpus"``: only then do at least
    `PERCENTILE` percent of the measured clips pass. Otherwise the judge keeps its own threshold, ``"default"``.
    """
    values = [value for value in values if value is not None]
    if not values:
        raise ValueError("no clip gave a value")
    share, method = (100 - PERCENTILE, "lower") if judge.fails_below else (PERCENTILE, "higher")
    measured = float(np.percentile(values, share, method=method))
    threshold, source = float(judge.threshold), "default"
    if measured > RESOLUTION:
        # 4 significant digits, away from failing: another machine's last digit fails no clip.
        exact = Decimal(repr(measured))
        rounding = ROUND_FLOOR if judge.fails_below else ROUND_CEILING
        threshold = float(exact.quantize(Decimal(1).scaleb(exact.adjusted() - 3), rounding=rounding))
        source = "corpus"
    return {"threshold": threshold, "unit": judge.unit, "clips": len(values), "measured": measured, "source": source}


def read_thresholds(thresholds: str | Path | Mapping) -> dict[str, float]:
    """The threshold per judge name, from a file that calibration wrote or from the mapping it holds.

    Raises `ValueError` when it is not such a file or mapping, or names a judge that `JUDGES` lacks.
    """
    content, where = thresholds, ""
    if isinstance(thresholds, (str, Path)):
        where = f"{thresholds}: "
        try:
            content = yaml.safe_load(Path(thresholds).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as error:
            raise ValueError(f"{where}not a YAML thresholds file: {error}") from error
    judges = content.get("judges") if isinstance(content, Mapping) else None
    if not isinstance(judges, Mapping):
        raise ValueError(f"{where}thresholds are a mapping with a mapping `judges`")
    unknown = [str(name) for name in judges if name not in JUDGES.names()]
    if unknown:
        raise ValueError(f"{where}unknown judge {', '.join(unknown)}; the judges are {', '.join(JUDGES.names())} "
                         "(`--custom_imports` registers a judge of your own)")
    found = {}
    for name, entry in judges.items():
        value = entry.get("threshold") if isinstance(entry, Mapping) else None
        finite = isinstance(value, (int, float)) and -sys.float_info.max <= value <= sys.float_info.max
        if isinstance(value, bool) or not finite:
            raise ValueError(f"{where}`{name}` needs a `threshold` that is a finite number, not {value!r}")
        found[name] = float(value)
    return found


# The defaults: a judge whose threshold no file gives uses its own.


@JUDGES.register("foot_skate")
@dataclass(frozen=True)
class FootSkate(Judge):
    """How far a planted foot slides, on average, in bone lengths per frame.

    It gives no verdict on a rig whose manifest names no feet. A clip with no planted foot passes with 0."""

    threshold: float = 0.1
    unit = "bone lengths per frame"

    def unmeasured(self, rig: Rig) -> str | None:
        return None if rig.manifest.foot_joints else "the rig names no feet"

    def value(self, clip: JudgedClip) -> float:
        # Contact does not read the facing, and a body rolled on its side has none.
        feet = dataclasses.replace(resolve(clip.rig.manifest, clip.rig.template.names), facing_indices=())
        return foot_skate(clip.positions, contact_flags(clip.positions, feet), scale=clip.bone)


@JUDGES.register("bone_length_drift")
@dataclass(frozen=True)
class BoneLengthDrift(Judge):
    """How far the bones are from the rig's own lengths, on average, in bone lengths. A clip with rotations from
    `sample` has rigid bones, so this finds a file whose joints translate or whose skeleton is not the rig's."""

    threshold: float = 0.01

    def value(self, clip: JudgedClip) -> float:
        template = clip.rig.template
        return bone_length_drift(clip.positions, template.parents, template.offsets, scale=clip.bone)


@JUDGES.register("ground_penetration")
@dataclass(frozen=True)
class GroundPenetration(Judge):
    """The deepest any joint goes below the ground on any frame, in bone lengths; 0 when none does."""

    threshold: float = 0.5

    def value(self, clip: JudgedClip) -> float:
        return max(0.0, -float(clip.positions[..., 1].min())) / clip.bone


@JUDGES.register("jitter")
@dataclass(frozen=True)
class Jitter(Judge):
    """How much the joints shake: the third difference of their positions, the mean over joints and the median over
    frames, in bone lengths per frame; 0 with fewer than 4 frames."""

    threshold: float = 0.5
    unit = "bone lengths per frame"

    def value(self, clip: JudgedClip) -> float:
        if len(clip.positions) < 4:
            return 0.0
        shake = np.linalg.norm(np.diff(clip.positions, n=3, axis=0), axis=-1)
        return float(np.median(shake.mean(axis=1))) / clip.bone


@JUDGES.register("frozen_motion")
@dataclass(frozen=True)
class FrozenMotion(Judge):
    """How much the clip moves, in bone lengths: the larger of its most active joints' spread and its root's
    (`poseydon.build.clips.activity`). It passes at the threshold or above."""

    threshold: float = 0.1
    fails_below = True

    def value(self, clip: JudgedClip) -> float:
        return max(activity(clip.positions)) / clip.bone


@JUDGES.register("root_teleport")
@dataclass(frozen=True)
class RootTeleport(Judge):
    """The largest change of the root's step from one frame to the next, in bone lengths per frame, so a fast run is no
    teleport; 0 with fewer than 3 frames."""

    threshold: float = 1.5
    unit = "bone lengths per frame"

    def value(self, clip: JudgedClip) -> float:
        if len(clip.positions) < 3:
            return 0.0
        return float(np.linalg.norm(np.diff(clip.positions[:, 0], n=2, axis=0), axis=-1).max()) / clip.bone


def _template_positions(anim: Animation, rig: Rig) -> np.ndarray:
    """``anim``'s positions of the joints of ``rig.template``, in the template's order."""
    index = {name: j for j, name in enumerate(anim.names)}
    missing = [name for name in rig.template.names if name not in index]
    if missing:
        raise ValueError(
            f"{rig.record.rig}: the clip lacks {len(missing)} of the rig's joints ({', '.join(missing[:4])})")
    return anim.global_positions()[:, [index[name] for name in rig.template.names]]


def stands_in_source(anim: Animation, rig: Rig) -> bool:
    """Whether ``anim`` stands in the source rig's space (`export` with ``representation="source"``), not the prepared one.

    The joints only the source rig has decide. A rig with none is told by its size, and raises `ValueError` when its
    two sizes are within 10% of each other.
    """
    positions = _template_positions(anim, rig)
    record, template = rig.record, rig.template
    if not record.rest:
        raise ValueError(f"`{record.rig}`'s preproc.npz records no rest skeleton: prepare the corpus again")
    only = set(map(str, record.rest["names"])) - set(record.reduction.source_names)
    if only:
        return not only.isdisjoint(anim.names)

    rest = np.linalg.norm(template.offsets, axis=-1)
    bones = [j for j in range(1, len(rest)) if rest[j] > BONE_TOLERANCE]
    if not bones or not len(positions):
        return False
    lengths = np.linalg.norm(positions[:, bones] - positions[:, template.parents[bones]], axis=-1)
    ratio = float(np.median(lengths / rest[bones]))
    if not math.isfinite(ratio) or ratio <= 0:
        return False
    _, space = record.placement(template)
    scale = float(np.linalg.norm(space[:3, 0]))
    if abs(math.log(scale)) < math.log(1.1):
        raise ValueError(
            f"{record.rig}: the source rig and the prepared one have the same joints and nearly the same size, so the "
            "clip does not say which space it stands in; pass `representation` (`--representation`)")
    return abs(math.log(ratio * scale)) < abs(math.log(ratio))


def judge_clip(
    anim: Animation, rig: Rig, judges: Iterable[Judge], *, source: bool = False
) -> list[tuple[Judge, float | None, bool]]:
    """Each of ``judges`` with its value on ``anim`` and whether that passes, in the order given; a judge whose
    `Judge.unmeasured` gives a reason for ``rig`` is left out.

    ``source`` says that the clip stands in the source rig's space: it is placed back in the prepared one, the exact
    inverse of an `export` without ``facing_from``. An export made with ``--facing-from`` can stand at another height on
    a corpus that grounds each clip (`ground_clip`). A clip with a position that is not finite is not measured: every
    value in the list is None and none passes; a value that is not finite (a square that overflows) is None and does not pass
    either. Raises `ValueError` for a clip with no frame or without the rig's joints.
    """
    positions = _template_positions(anim, rig)
    if not len(positions):
        raise ValueError(f"{rig.record.rig}: the clip has no frame to judge")
    judges = [judge for judge in judges if judge.unmeasured(rig) is None]
    if not np.isfinite(positions).all():
        return [(judge, None, False) for judge in judges]
    if source:
        _, space = rig.record.placement(rig.template)
        positions = positions @ space[:3, :3].T + space[:3, 3]
    clip = JudgedClip(positions, rig, mean_bone_length(rig.template.offsets))
    verdicts = []
    with np.errstate(over="ignore", invalid="ignore"):
        for judge in judges:
            value = float(judge.value(clip))
            finite = math.isfinite(value)
            verdicts.append((judge, value if finite else None, finite and bool(judge.passes(value))))
    return verdicts
