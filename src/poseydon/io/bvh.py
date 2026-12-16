"""BVH reading and writing.

One class, :class:`BVH`, holds a parsed file and converts both ways:
``BVH.read`` -> :class:`~poseydon.core.animation.Animation`, and
``BVH.from_animation`` -> a file.

Reading is LOSSLESS and total. BVH permits position channels on any joint,
not just the root, and exporters use them -- so the parser records whatever
the file declares instead of rejecting it. PoseYdon's rigid-bone assumption
is a property of ``RigidBodyAnimation``, applied by an explicit
:meth:`~poseydon.core.animation.Animation.as_rigid_body` call at the point
a caller actually needs it, not a rule the parser enforces.

End Sites are treated as ordinary joints with an offset, a name and no channels.
A name may be given in a nonstandard ``#name:`` comment; where it is missing --
the usual case, and every Truebones file -- one is derived from the parent.

A leaf that is a real joint (not an End Site) has no channels in a plain file, so
its own rotation is lost. ``BVH.from_animation(..., leaf_rotations=True)`` writes
it as a JOINT with rotation channels and a zero-offset ``End Site #synthetic``
below it; ``read`` drops exactly those marked End Sites, so the joint list is the
animation's own. Without the option no file carries the marker.

The MOTION block is parsed in a single vectorized pass rather than line by line,
which is where a naive parser spends nearly all its time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from poseydon.core.animation import Animation
from poseydon.core.rotations import QUAT_IDENTITY, euler_to_quat, quat_to_euler

CHANNEL_AXIS = {
    "Xrotation": "X",
    "Yrotation": "Y",
    "Zrotation": "Z",
}
_POSITION_CHANNELS = ("Xposition", "Yposition", "Zposition")
#: The order :meth:`BVH.write` emits when a joint declares none. It has to
#: agree with that default, or the struct and the file it writes disagree.
DEFAULT_ROTATION_ORDER = "ZYX"
_DEFAULT_ROTATION_CHANNELS = tuple(f"{axis}rotation" for axis in DEFAULT_ROTATION_ORDER)

#: Marks the End Site `leaf_rotations` adds under a real leaf joint; `read` drops it.
SYNTHETIC_END = "#synthetic"

def _number(value: float) -> str:
    """Six decimals, or nine significant digits where that says more: a rig a few hundredths of a
    unit across (Objaverse assets under a 0.01 scale) would lose its motion to six decimals."""
    return f"{value:.6f}" if abs(value) >= 1.0 else f"{value:.9g}"


# the name runs to the end of the line: Objaverse joints are named `Bip001 L Finger0Nub`
_END_SITE_RE = re.compile(r"End\s+Site\s*(?:#\s*name:\s*(.+?))?\s*$", re.IGNORECASE)


class BvhParseError(Exception):
    """Raised when a BVH file cannot be parsed."""


def _parse_hierarchy(text: str):
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []

    def add(name: str) -> int:
        names.append(name)
        parents.append(stack[-1] if stack else -1)
        offsets.append([0.0, 0.0, 0.0])
        channels.append([])
        return len(names) - 1

    synthetic: list[int] = []
    pending: int | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("ROOT ", "JOINT ")):
            pending = add(line.split(None, 1)[1].strip())
        elif line.upper().startswith("END SITE"):
            match = _END_SITE_RE.match(line)
            name = match.group(1) if match and match.group(1) else None
            if name is None:
                name = f"{names[stack[-1]]}_End" if stack else "End"
            pending = add(name)
            if SYNTHETIC_END in line:
                synthetic.append(pending)
        elif line.startswith("{"):
            if pending is None:
                raise BvhParseError("found '{' before any ROOT, JOINT or End Site")
            stack.append(pending)
            pending = None
        elif line.startswith("}"):
            if not stack:
                raise BvhParseError("unbalanced '}' in HIERARCHY")
            stack.pop()
        elif line.startswith("OFFSET"):
            if not stack:
                raise BvhParseError("OFFSET outside of any joint block")
            offsets[stack[-1]] = [float(v) for v in line.split()[1:4]]
        elif line.startswith("CHANNELS"):
            if not stack:
                raise BvhParseError("CHANNELS outside of any joint block")
            parts = line.split()
            count = int(parts[1])
            spec = parts[2 : 2 + count]
            if len(spec) != count:
                raise BvhParseError(f"CHANNELS declares {count} names, found {len(spec)}")
            channels[stack[-1]] = spec

    if stack:
        raise BvhParseError("unbalanced '{' in HIERARCHY")
    if not names:
        raise BvhParseError("no joints found in HIERARCHY")

    if synthetic:   # leaves, so no kept joint has one as its parent
        keep = [j for j in range(len(names)) if j not in set(synthetic)]
        new = {old: i for i, old in enumerate(keep)}
        names = [names[j] for j in keep]
        parents = [new[parents[j]] if parents[j] >= 0 else -1 for j in keep]
        offsets = [offsets[j] for j in keep]
        channels = [channels[j] for j in keep]

    return (
        tuple(names),
        np.array(parents, dtype=np.int32),
        np.array(offsets, dtype=np.float64),
        channels,
    )


def _parse_motion(text: str, n_channels: int) -> tuple[np.ndarray, float]:
    lines = text.strip().splitlines()
    n_frames: int | None = None
    frame_time: float | None = None
    start = 0
    for index, raw in enumerate(lines):
        line = raw.strip()
        if line.lower().startswith("frames:"):
            n_frames = int(line.split(":", 1)[1])
        elif line.lower().startswith("frame time:"):
            frame_time = float(line.split(":", 1)[1])
            start = index + 1
            break
    if n_frames is None or frame_time is None:
        raise BvhParseError("MOTION block is missing 'Frames:' or 'Frame Time:'")

    block = " ".join(lines[start:])
    values = np.fromstring(block, sep=" ", dtype=np.float64)
    expected = n_frames * n_channels
    if values.size != expected:
        raise BvhParseError(
            f"MOTION block declares {n_frames} frames of {n_channels} channels "
            f"({expected} values) but contains {values.size}"
        )
    return values.reshape(n_frames, n_channels), frame_time


def _channels_to_arrays(values, channels, n_joints):
    """Per-joint rotations and positions, straight from the MOTION columns.

    Every joint gets a (F, 3) position slot -- zero-filled if it declared no
    position channels. No contract enforcement: callers decide what a
    non-root position column means. Shared by ``_channels_to_local`` (which
    rejects non-root translation) and ``poseydon.preproc.sanitize_bvh`` (which
    doesn't).

    Joints are grouped by rotation order and converted in one call per order
    rather than one per joint. A 63-joint skeleton otherwise pays 63 separate
    SciPy round trips, which dominates parsing.
    """
    n_frames = values.shape[0]
    rotations = np.broadcast_to(QUAT_IDENTITY, (n_frames, n_joints, 4)).copy()
    positions = np.zeros((n_frames, n_joints, 3), dtype=np.float64)

    by_order: dict[str, list[tuple[int, list[int]]]] = {}
    column = 0
    for joint, spec in enumerate(channels):
        if not spec:
            continue
        columns = {name: column + offset for offset, name in enumerate(spec)}
        column += len(spec)

        for axis_index, name in enumerate(_POSITION_CHANNELS):
            if name in columns:
                positions[:, joint, axis_index] = values[:, columns[name]]

        rotation_names = [n for n in spec if n in CHANNEL_AXIS]
        if rotation_names:
            order = "".join(CHANNEL_AXIS[n] for n in rotation_names)
            by_order.setdefault(order, []).append(
                (joint, [columns[n] for n in rotation_names])
            )

    for order, entries in by_order.items():
        joints = [joint for joint, _ in entries]
        picks = np.array([cols for _, cols in entries])
        # (J_group, F, 3) -> one conversion for the whole group
        angles = values[:, picks].transpose(1, 0, 2)
        rotations[:, joints] = euler_to_quat(
            angles.reshape(-1, 3), order
        ).reshape(len(joints), n_frames, 4).transpose(1, 0, 2)

    return rotations, positions


@dataclass(frozen=True)
class BVH:
    """A parsed BVH file: exactly what the file declares, nothing dropped.

    ``translations`` carries every joint's per-frame position channels. A
    joint that declares none gets its own ``OFFSET`` repeated instead of
    zeros -- zeros would read as "coincident with my parent" once the pair
    is interpreted as a local transform, and it also makes the rigid case
    fall out of the general one exactly (see
    :func:`poseydon.core.kinematics.forward_kinematics`).
    """

    names: tuple[str, ...]
    parents: np.ndarray
    offsets: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray
    channels: tuple[tuple[str, ...], ...]
    fps: float

    @classmethod
    def read_names(cls, path: str | Path) -> tuple[str, ...]:
        """Just the joint-name tuple, parsing only the HIERARCHY block.

        The same first step as :meth:`read` -- ``text.partition("MOTION")``
        then ``_parse_hierarchy(head)`` -- stopped short of the MOTION block,
        which is where a full parse spends nearly all its time. For a caller
        that only needs to compare joint sets across a large corpus (choosing
        a rest reference by modal skeleton, say), this is a small honest
        reuse rather than a second parser.
        """
        text = Path(path).read_text()
        head, marker, _motion = text.partition("MOTION")
        if not marker:
            raise BvhParseError(f"{path}: no MOTION block found")
        names, _parents, _offsets, _channels = _parse_hierarchy(head)
        return names

    @classmethod
    def read(cls, path: str | Path) -> BVH:
        """Parse a BVH file. Never rejects a legal file."""
        text = Path(path).read_text()
        head, marker, motion = text.partition("MOTION")
        if not marker:
            raise BvhParseError(f"{path}: no MOTION block found")

        names, parents, offsets, channels = _parse_hierarchy(head)
        n_channels = sum(len(spec) for spec in channels)
        values, frame_time = _parse_motion(motion, n_channels)
        if frame_time <= 0.0:
            raise BvhParseError(f"{path}: non-positive Frame Time {frame_time}")
        rotations, translations = _channels_to_arrays(values, channels, len(names))

        for joint, spec in enumerate(channels):
            if not any(name in spec for name in _POSITION_CHANNELS):
                translations[:, joint] = offsets[joint]

        return cls(
            names=names,
            parents=parents,
            offsets=offsets,
            rotations=rotations,
            translations=translations,
            channels=tuple(tuple(spec) for spec in channels),
            fps=1.0 / frame_time,
        )

    def to_animation(self) -> Animation:
        """The parsed file as an :class:`Animation`, still lossless.

        Call ``.as_rigid_body()`` on the result to impose the rigid-bone
        assumption and choose what happens to per-joint translation.
        """
        return Animation(
            rotations=self.rotations,
            translations=self.translations,
            offsets=self.offsets,
            parents=self.parents,
            names=self.names,
            fps=self.fps,
        )

    @classmethod
    def from_animation(
        cls, animation: Animation, channels: tuple[tuple[str, ...], ...] | None = None,
        leaf_rotations: bool = False,
    ) -> BVH:
        """Prepare an animation for writing.

        By default joints are given position channels only where they actually
        translate, so a rigid animation writes the ordinary ``6 channels on the
        root, 3 elsewhere`` layout. Pass ``channels`` to declare a specific
        layout instead: undoing ``EnforceRigid`` has to restore the source
        file's declaration even though the values in those channels are now the
        constant rest offsets, so the returned rig is structurally the one the
        user supplied.

        ``leaf_rotations`` keeps the rotation of a leaf joint: it is written as a
        JOINT with rotation channels (where ``channels`` gives it none; position
        channels too where it translates) and a
        zero-offset End Site marked `SYNTHETIC_END`, which `read` drops again.
        """
        if leaf_rotations:
            n = animation.n_joints
            leaves = [j for j in range(1, n) if j not in {int(p) for p in animation.parents}]
            if channels is None:
                channels = cls.from_animation(animation).channels
            channels = [tuple(spec) for spec in channels]
            moves = ~np.all(np.isclose(animation.translations, animation.offsets[np.newaxis], atol=1e-9), axis=(0, 2))
            for j in leaves:
                channels[j] = channels[j] or ((*_POSITION_CHANNELS, *_DEFAULT_ROTATION_CHANNELS) if moves[j]
                                              else _DEFAULT_ROTATION_CHANNELS)
            extra = len(leaves)
            animation = Animation(
                rotations=np.concatenate([animation.rotations, np.broadcast_to(QUAT_IDENTITY, (animation.n_frames, extra, 4))], axis=1),
                translations=np.concatenate([animation.translations, np.zeros((animation.n_frames, extra, 3))], axis=1),
                offsets=np.concatenate([animation.offsets, np.zeros((extra, 3))]),
                parents=np.concatenate([animation.parents, np.array(leaves, dtype=animation.parents.dtype)]),
                names=(*animation.names, *(animation.names[j] + SYNTHETIC_END for j in leaves)),
                fps=animation.fps,
            )
            channels += [()] * extra
        if channels is None:
            moves = ~np.all(
                np.isclose(animation.translations, animation.offsets[np.newaxis], atol=1e-9),
                axis=(0, 2),
            )
            children = _children_of(animation.parents)
            built = []
            for joint in range(animation.n_joints):
                if not children[joint]:
                    built.append(())
                elif joint == 0 or moves[joint]:
                    built.append((*_POSITION_CHANNELS, *_DEFAULT_ROTATION_CHANNELS))
                else:
                    built.append(_DEFAULT_ROTATION_CHANNELS)
            channels = tuple(built)
        elif len(channels) != animation.n_joints:
            raise ValueError(
                f"channels declares {len(channels)} joints but the animation has "
                f"{animation.n_joints}"
            )

        return cls(
            names=animation.names,
            parents=animation.parents,
            offsets=animation.offsets,
            rotations=animation.rotations,
            translations=animation.translations,
            channels=tuple(tuple(spec) for spec in channels),
            fps=animation.fps,
        )

    def write(self, path: str | Path, order: str = DEFAULT_ROTATION_ORDER) -> None:
        """Write to a BVH file.

        Leaf joints become ``End Site`` entries, carrying a ``#name:`` comment
        only where :meth:`read` would not derive that name on its own, so a
        round trip preserves joint count, naming, and the source's notation.

        ``order`` is the fallback for a joint that declares no rotation
        channels. A joint that DOES declare them is written in its own order:
        the declaration and the numbers under it have to agree, and a rig
        restored to a source file's layout carries that source's order (the
        Truebones corpus is ``ZXY`` throughout, not this default). Writing one
        order under another joint's label is how a faithful hierarchy still
        plays back as a different pose.
        """
        children = _children_of(self.parents)

        lines: list[str] = ["HIERARCHY"]
        _write_joint(lines, self, children, 0, 0, order)

        lines.append("MOTION")
        lines.append(f"Frames: {self.rotations.shape[0]}")
        # 10 decimals, not the conventional 6: BVH stores the frame TIME, so 30 fps (0.0333...) at 6
        # reads back as 30.0003 and fails an fps check against a manifest; 10 keeps it within 3e-8.
        lines.append(f"Frame Time: {1.0 / self.fps:.10f}")

        # The order `_write_joint` visits them in, not index order: the two
        # agree only when the indices are already depth-first, and a merely
        # topological order shifts every later column onto the wrong joint.
        jointed = [j for j in _depth_first(children) if children[j]]
        # Grouped by declared order, one conversion per group -- the same shape
        # as `_channels_to_arrays` on the way in, for the same reason.
        angles = np.empty((self.rotations.shape[0], len(jointed), 3), dtype=np.float64)
        groups: dict[str, list[int]] = {}
        for position, joint in enumerate(jointed):
            groups.setdefault(self._rotation_order(joint, order), []).append(position)
        for spelling, positions in groups.items():
            angles[:, positions] = quat_to_euler(
                self.rotations[:, [jointed[p] for p in positions]], spelling
            )
        # One column per channel, in each joint's own written sequence.
        columns = []
        for index, joint in enumerate(jointed):
            spelling = self._rotation_order(joint, order)
            for name in self._layout(joint, order):
                if name in _POSITION_CHANNELS:
                    columns.append(self.translations[:, joint, _POSITION_CHANNELS.index(name)])
                else:
                    columns.append(angles[:, index, spelling.index(CHANNEL_AXIS[name])])
        for row in np.stack(columns, axis=1):
            lines.append(" ".join(_number(value) for value in row))

        Path(path).write_text("\n".join(lines) + "\n")

    def _has_position(self, joint: int) -> bool:
        return any(name in self.channels[joint] for name in _POSITION_CHANNELS)

    def _layout(self, joint: int, fallback: str) -> tuple[str, ...]:
        """The channels written for ``joint``, in the sequence written.

        A complete declaration -- three rotations, and either no positions or
        all three -- is kept verbatim, interleaving included: rotations before
        positions is as legal as after, and the restored file has to be the
        layout the user supplied. Anything else gets positions (if any) first,
        then the rotation order.
        """
        declared = self.channels[joint]
        n_positions = sum(name in _POSITION_CHANNELS for name in declared)
        n_rotations = sum(name in CHANNEL_AXIS for name in declared)
        if n_rotations == 3 and n_positions in (0, 3) and len(set(declared)) == len(declared) == 3 + n_positions:
            return tuple(declared)
        rotations = tuple(f"{axis}rotation" for axis in self._rotation_order(joint, fallback))
        return (*_POSITION_CHANNELS, *rotations) if self._has_position(joint) else rotations

    def _rotation_order(self, joint: int, fallback: str) -> str:
        """This joint's declared rotation order, or ``fallback`` if it has none."""
        declared = "".join(
            CHANNEL_AXIS[name] for name in self.channels[joint] if name in CHANNEL_AXIS
        )
        return declared if len(declared) == 3 else fallback


def _children_of(parents: np.ndarray) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in range(parents.size)]
    for joint in range(1, parents.size):
        children[int(parents[joint])].append(joint)
    return children


def _depth_first(children: list[list[int]]) -> list[int]:
    """Joint indices in the pre-order :func:`_write_joint` emits them."""
    order: list[int] = []
    stack = [0]
    while stack:
        joint = stack.pop()
        order.append(joint)
        stack.extend(reversed(children[joint]))
    return order


def _write_joint(lines, bvh, children, joint, depth, order) -> None:
    pad = "\t" * depth
    is_end_site = not children[joint]

    if is_end_site:
        # Named only where `read` would not derive the name (`<parent>_End`): most files, every
        # Truebones one, never use the nonstandard comment. ponytail: a source spelling out
        # `#name: <parent>_End` comes back unnamed; record the style per file if a corpus does that.
        derived = f"{bvh.names[bvh.parents[joint]]}_End"
        named = "" if bvh.names[joint] == derived else f" #name: {bvh.names[joint]}"
        if bvh.names[joint].endswith(SYNTHETIC_END):
            named = f" {SYNTHETIC_END}"
        lines.append(f"{pad}End Site{named}")
    elif joint == 0:
        lines.append(f"{pad}ROOT {bvh.names[joint]}")
    else:
        lines.append(f"{pad}JOINT {bvh.names[joint]}")

    lines.append(f"{pad}{{")
    ox, oy, oz = bvh.offsets[joint]
    lines.append(f"{pad}\tOFFSET {_number(ox)} {_number(oy)} {_number(oz)}")

    if not is_end_site:
        layout = bvh._layout(joint, order)
        lines.append(f"{pad}\tCHANNELS {len(layout)} {' '.join(layout)}")
        for child in children[joint]:
            _write_joint(lines, bvh, children, child, depth + 1, order)

    lines.append(f"{pad}}}")
