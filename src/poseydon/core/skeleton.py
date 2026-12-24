"""Skeleton manifests.

Everything the reference kept as Python literals in ``param_utils.py`` --
per-species face-joint indices, contact thresholds, taxonomy -- lives here as
per-skeleton YAML instead. Joints are referenced by NAME, never by index, so a
re-exported rig fails loudly rather than silently mirroring the character.
"""

from __future__ import annotations

import dataclasses
import difflib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from poseydon.core.authority import AuthorityPolicy, SourceArtifacts

# Mean of the 21 SMPL bone lengths used by the reference as its scale target.
# The reference calls this HML_AVG_BONELEN; its docstring claims "longest
# armature" but the code takes the mean, and the code is what ran.
HML_MEAN_BONE_LENGTH = 0.20921428571428569

_KNOWN_KEYS = frozenset(
    {
        "base",
        "skeleton",
        "rest_pose",
        "up_axis",
        "facing",
        "foot_joints",
        "fps",
        "contact",
        "promote_root",
        "ground",
        "tags",
        "authority",
        "artifacts",
    }
)


class ManifestError(Exception):
    """Raised when a skeleton manifest is malformed."""


@dataclass(frozen=True)
class FacingPair:
    """One across-body vector, as (right - left)."""

    right: str
    left: str


@dataclass(frozen=True)
class ContactParams:
    """Ground-contact thresholds, in scale-normalized units.

    ``max_speed`` is a genuine speed in units per frame. The reference stores
    0.002 and compares it against a SQUARED displacement, so its effective
    threshold is sqrt(0.002) ~= 0.045; that value is what belongs here.
    """

    max_height: float
    max_speed: float


@dataclass(frozen=True)
class SkeletonManifest:
    name: str
    #: The across-body pairs. None or empty is a rig with no left and right, as `facing: null` in a file.
    facing: tuple[FacingPair, ...]
    #: Foot-contact thresholds; a dataset supplies them (`labels.contact`).
    contact: ContactParams | None = None
    #: The file it was read from; None for a manifest made in Python.
    source: Path | None = None
    #: Filename of the clip whose first frame is this rig's rest pose, relative to the rig's RAW source directory (e.g.
    #: "__IdleLoop.bvh"). Not a path, because consumers resolve it in different domains: stage 1 wants
    #: `source/<Rig>/<file>`, everything downstream the prepared clip `clips/<Rig>/<action>.bvh`.
    rest_pose: str | None = None
    #: The source's up axis, ``"+Y"`` to ``"-Z"``. A BVH does not record it,
    #: so a rig authored Z-up has to say so; stage 1 turns it to +Y up first.
    up_axis: str = "+Y"
    extra_yaw_deg: float = 0.0
    foot_joints: tuple[str, ...] = ()
    fps: float | None = None
    #: The body joint to make the root when the file roots at a ground locator
    #: (`poseydon.build.prepare.PromoteRoot`).
    promote_root: str | None = None
    #: This rig's own ground mode, overriding the dataset's (`PutOnGround`).
    ground: str | None = None
    tags: tuple[str, ...] = ()
    authority: AuthorityPolicy = field(default_factory=AuthorityPolicy)
    artifacts: SourceArtifacts = field(default_factory=SourceArtifacts)

    def __post_init__(self) -> None:
        """Check the values and normalize them, so that a wrong manifest is refused when it is made."""
        where = self.source or f"manifest of `{self.name}`"
        _check_name(self.name, where)
        facing = () if self.facing is None else self.facing
        if not isinstance(facing, (tuple, list)):
            raise ManifestError(f"{where}: `facing` must be a tuple of `FacingPair(right=..., left=...)`, got {facing!r}")
        for i, pair in enumerate(facing):
            if not isinstance(pair, FacingPair):
                raise ManifestError(f"{where}: `facing[{i}]` must be a `FacingPair(right=..., left=...)`, got {pair!r}")
            _joint(pair.right, where, f"facing[{i}].right")
            _joint(pair.left, where, f"facing[{i}].left")
        contact = self.contact
        if contact is not None:
            if not isinstance(contact, ContactParams):
                raise ManifestError(f"{where}: `contact` must be a `ContactParams`, got {contact!r}")
            contact = _contact(dataclasses.asdict(contact), where)
        up_raw = str(self.up_axis).strip().upper()
        up_axis = up_raw if up_raw[:1] in "+-" else f"+{up_raw}"
        if up_axis[1:] not in ("X", "Y", "Z") or len(up_axis) != 2:
            raise ManifestError(f"{where}: `up_axis` must be X, Y or Z with an optional sign, got `{up_raw}`")
        # A bare string would be read letter by letter.
        if not isinstance(self.foot_joints, (tuple, list)):
            raise ManifestError(f"{where}: `foot_joints` must be a list of joint names, got {self.foot_joints!r}")
        if self.promote_root is not None:
            _joint(self.promote_root, where, "promote_root")
        if self.ground is not None and self.ground not in ("joints", "mesh"):
            raise ManifestError(f"{where}: `ground` must be `joints` or `mesh`, got `{self.ground}`")
        if not isinstance(self.tags, (tuple, list)):
            raise ManifestError(f"{where}: `tags` must be a list, got {self.tags!r}")
        if not isinstance(self.authority, AuthorityPolicy):
            raise ManifestError(f"{where}: `authority` must be an `AuthorityPolicy`, got {self.authority!r}")
        if not isinstance(self.artifacts, SourceArtifacts):
            raise ManifestError(f"{where}: `artifacts` must be a `SourceArtifacts`, got {self.artifacts!r}")
        # As `_build` makes them, so that a manifest equals itself read back.
        artifacts = SourceArtifacts(**{
            key: None if value is None else Path(str(value)) for key, value in vars(self.artifacts).items()
        })
        if self.authority == AuthorityPolicy() and artifacts == SourceArtifacts():
            if self.rest_pose is not None:
                artifacts = SourceArtifacts(bvh=Path(str(self.rest_pose)))
        else:
            _check_sources(self.authority, artifacts, where)
        for key, value in (
            ("facing", tuple(facing)),
            ("contact", contact),
            ("rest_pose", None if self.rest_pose is None else str(self.rest_pose)),
            ("up_axis", up_axis),
            ("extra_yaw_deg", _number(self.extra_yaw_deg, where, "extra_yaw_deg")),
            ("foot_joints", tuple(_joint(j, where, "foot_joints") for j in self.foot_joints)),
            ("fps", None if self.fps is None else _number(self.fps, where, "fps")),
            ("tags", tuple(str(t) for t in self.tags)),
            ("artifacts", artifacts),
        ):
            object.__setattr__(self, key, value)

    @classmethod
    def load(
        cls, manifest: str | Path | Mapping | SkeletonManifest, defaults: Mapping | None = None
    ) -> SkeletonManifest:
        """A manifest from a YAML file (its path), from a mapping with the keys of that file, or one already made.

        ``defaults`` fills keys a file or mapping leaves out; a dataset passes its ``labels.contact`` as
        ``{"contact": ...}`` (`contact_defaults`). Of a `SkeletonManifest`, only a ``contact`` of None is filled.
        A mapping takes no ``base``, and is not changed.
        """
        if isinstance(manifest, SkeletonManifest):
            contact = (defaults or {}).get("contact")
            if manifest.contact is not None or contact is None:
                return manifest
            where = manifest.source or f"manifest of `{manifest.name}`"
            return dataclasses.replace(manifest, contact=_contact(contact, where))
        if isinstance(manifest, Mapping):
            data, source = dict(manifest), None
            skeleton = data.get("skeleton")
            where = "a manifest given as a mapping" if skeleton in (None, "") else f"manifest of `{skeleton}`"
            if "base" in data:
                raise ManifestError(
                    f"{where}: `base` names a file beside the manifest file, so a mapping cannot have it; "
                    "write the keys out"
                )
            _refuse_unknown_keys(data, where)
        else:
            source = where = Path(manifest).resolve()
            data = _load_with_base(source, seen=[])
        for key, value in (defaults or {}).items():
            data.setdefault(key, value)
        return _build(data, where, source)

    def to_mapping(self) -> dict:
        """The manifest as the keys of its YAML file: `load` reads it back as an equal manifest, but for `source`."""
        facing = None
        if self.facing:
            facing = {f"pair_{i}": {"right": str(pair.right), "left": str(pair.left)}
                      for i, pair in enumerate(self.facing, 1)}
            if self.extra_yaw_deg != 0:
                facing["extra_yaw_deg"] = float(self.extra_yaw_deg)
        elif self.extra_yaw_deg != 0:
            where = self.source or f"manifest of `{self.name}`"
            raise ManifestError(f"{where}: `extra_yaw_deg` turns the pairs of `facing`, and a file with no pair "
                                "cannot hold it")
        mapping: dict = {"skeleton": str(self.name), "facing": facing}
        if self.rest_pose is not None:
            mapping["rest_pose"] = str(self.rest_pose)
        if self.up_axis != "+Y":
            mapping["up_axis"] = str(self.up_axis)
        if self.foot_joints:
            mapping["foot_joints"] = [str(joint) for joint in self.foot_joints]
        if self.fps is not None:
            mapping["fps"] = float(self.fps)
        if self.contact is not None:
            mapping["contact"] = dataclasses.asdict(self.contact)
        if self.promote_root is not None:
            mapping["promote_root"] = str(self.promote_root)
        if self.ground is not None:
            mapping["ground"] = str(self.ground)
        if self.tags:
            mapping["tags"] = [str(tag) for tag in self.tags]
        # What `__post_init__` fills in by itself stays out.
        filled = SourceArtifacts() if self.rest_pose is None else SourceArtifacts(bvh=Path(self.rest_pose))
        if self.authority != AuthorityPolicy() or self.artifacts != filled:
            mapping["authority"] = {key: str(value) for key, value in vars(self.authority).items()}
            mapping["artifacts"] = {key: None if value is None else str(value)
                                    for key, value in vars(self.artifacts).items()}
        return mapping


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ManifestError(f"{path}: manifest must be a YAML mapping")
    return loaded


def _refuse_unknown_keys(data: Mapping, where: str | Path) -> None:
    unknown = [str(key) for key in set(data) - _KNOWN_KEYS]
    if not unknown:
        return
    key = min(unknown)
    # `base` is a key of files only, so a mapping is never offered it.
    known = _KNOWN_KEYS if isinstance(where, Path) else _KNOWN_KEYS - {"base"}
    close = difflib.get_close_matches(key, sorted(known), n=1)
    hint = f", did you mean `{close[0]}`?" if close else ""
    raise ManifestError(f"{where}: unknown key `{key}`{hint}")


def _load_with_base(path: Path, seen: list[Path]) -> dict:
    if path in seen:
        chain = " -> ".join(p.name for p in [*seen, path])
        raise ManifestError(f"circular `base:` chain: {chain}")
    data = _read_yaml(path)
    _refuse_unknown_keys(data, path)

    base_name = data.pop("base", None)
    if base_name is None:
        return data

    base_path = (path.parent / str(base_name)).resolve()
    merged = _load_with_base(base_path, [*seen, path])
    merged.update(data)
    return merged


def _require(data: dict, key: str, where: str | Path):
    if key not in data:
        raise ManifestError(f"{where}: missing required section `{key}`")
    return data[key]


def _joint(value, where: str | Path, key: str) -> str:
    """A joint name; YAML reads an unquoted number (or ``yes``, ``null``) as something else, never a name."""
    if not isinstance(value, str):
        raise ManifestError(f"{where}: `{key}` names joints, never indexes them; got {value!r} (quote a name)")
    return value


def _check_name(name, where: str | Path) -> None:
    if not isinstance(name, str) or not name:
        raise ManifestError(f"{where}: `skeleton` must be a name, got {name!r}")
    if "__" in name:
        raise ManifestError(
            f"{where}: skeleton name `{name}` contains the reserved separator `__`, "
            "which is used between skeleton and action in clip ids"
        )


def _number(value, where: str | Path, key: str) -> float:
    try:
        number = None if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = None
    if number is None or not math.isfinite(number):
        raise ManifestError(f"{where}: `{key}` must be a finite number, got {value!r}")
    return number


def _contact(raw, where: str | Path) -> ContactParams:
    if not isinstance(raw, Mapping):
        raise ManifestError(f"{where}: `contact` must be a mapping, got {raw!r}")
    for key in ("max_height", "max_speed"):
        if key not in raw:
            raise ManifestError(f"{where}: contact is missing `{key}`")
    return ContactParams(
        max_height=_number(raw["max_height"], where, "contact.max_height"),
        max_speed=_number(raw["max_speed"], where, "contact.max_speed"),
    )


def _check_sources(authority: AuthorityPolicy, artifacts: SourceArtifacts, where: str | Path) -> None:
    """Refuse an authority whose source the artifacts do not name."""
    if getattr(artifacts, authority.motion) is None:
        raise ManifestError(
            f"{where}: motion authority `{authority.motion}` requires an "
            f"artifacts.{authority.motion} source"
        )
    if getattr(artifacts, authority.skeleton) is None:
        raise ManifestError(
            f"{where}: skeleton authority `{authority.skeleton}` requires an "
            f"artifacts.{authority.skeleton} source"
        )
    if authority.surface == "fbx" and artifacts.fbx is None:
        raise ManifestError(
            f"{where}: surface authority `fbx` requires an artifacts.fbx source"
        )


def _build(data: dict, where: str | Path, source: Path | None) -> SkeletonManifest:
    """The manifest of a file's or a mapping's keys; ``where`` starts every message."""
    name = _require(data, "skeleton", where)
    if name is not None:
        name = str(name)
    # Checked here too, so that the message of a mapping with no usable name starts with ``where``.
    _check_name(name, where)

    facing_raw = _require(data, "facing", where)
    # `facing: null` says the rig has no left and right (a plant, a machine part): it is never turned
    # to face an axis. Said outright, so that a forgotten pair is still an error.
    no_facing = facing_raw is None
    if no_facing:
        facing_raw = {}
    if not isinstance(facing_raw, Mapping):
        raise ManifestError(f"{where}: `facing` must be a mapping of named pairs")

    pairs = []
    for pair_name, pair in facing_raw.items():
        if pair_name == "extra_yaw_deg":
            continue
        if not isinstance(pair, Mapping):
            raise ManifestError(f"{where}: facing.{pair_name} must be a mapping")
        for side in ("right", "left"):
            if side not in pair:
                raise ManifestError(f"{where}: facing.{pair_name} is missing `{side}`")
        pairs.append(FacingPair(right=_joint(pair["right"], where, f"facing.{pair_name}.right"),
                                left=_joint(pair["left"], where, f"facing.{pair_name}.left")))
    if not pairs and not no_facing:
        raise ManifestError(f"{where}: `facing` declares no pairs (write `facing: null` for a rig with no left and right)")

    contact_raw = data.get("contact")
    contact = None if contact_raw is None else _contact(contact_raw, where)

    authority_raw = data.get("authority")
    artifacts_raw = data.get("artifacts")
    authority, artifacts = AuthorityPolicy(), SourceArtifacts()
    if authority_raw is not None or artifacts_raw is not None:
        if not isinstance(authority_raw, Mapping):
            raise ManifestError(f"{where}: `authority` must be a mapping")
        if not isinstance(artifacts_raw, Mapping):
            raise ManifestError(f"{where}: `artifacts` must be a mapping")
        try:
            authority = AuthorityPolicy(**authority_raw)
        except (TypeError, ValueError) as error:
            raise ManifestError(f"{where}: invalid authority: {error}") from error
        unknown = set(artifacts_raw) - {"bvh", "fbx", "textures"}
        if unknown:
            raise ManifestError(f"{where}: unknown artifacts key `{min(unknown)}`")
        artifacts = SourceArtifacts(**{
            key: None if value is None else Path(str(value))
            for key, value in artifacts_raw.items()
        })
        # Here too: given sources that are all empty would otherwise read as none given.
        _check_sources(authority, artifacts, where)

    ground = data.get("ground")
    foot_joints = data.get("foot_joints")
    tags = data.get("tags")
    return SkeletonManifest(
        name=name,
        facing=tuple(pairs),
        contact=contact,
        source=source,
        rest_pose=data.get("rest_pose"),
        up_axis=str(data.get("up_axis", "+Y")),
        extra_yaw_deg=facing_raw.get("extra_yaw_deg", 0.0),
        foot_joints=() if foot_joints is None else foot_joints,
        fps=data.get("fps"),
        promote_root=data.get("promote_root"),
        ground=None if ground is None else str(ground),
        tags=() if tags is None else tags,
        authority=authority,
        artifacts=artifacts,
    )


def resolve_joint(name: str, names: Sequence[str], *, context: str = "") -> int:
    """Index of ``name`` in ``names``, or a readable error naming alternatives."""
    try:
        return list(names).index(name)
    except ValueError:
        pass

    where = f" ({context})" if context else ""
    close = difflib.get_close_matches(name, list(names), n=3)
    if close:
        hint = ", did you mean " + " or ".join(f"`{c}`" for c in close) + "?"
    else:
        preview = ", ".join(list(names)[:10])
        more = "" if len(names) <= 10 else f", ... ({len(names)} total)"
        hint = f". Available joints: {preview}{more}"
    raise ManifestError(f"joint `{name}`{where} is not in the skeleton{hint}")


@dataclass(frozen=True)
class ResolvedSkeleton:
    """A manifest bound to a concrete joint ordering."""

    manifest: SkeletonManifest
    facing_indices: tuple[tuple[int, int], ...]
    foot_indices: tuple[int, ...]


def resolve(manifest: SkeletonManifest, names: Sequence[str]) -> ResolvedSkeleton:
    """Bind every joint name in ``manifest`` to an index in ``names``."""
    facing = tuple(
        (
            resolve_joint(pair.right, names, context=f"{manifest.name} facing.right"),
            resolve_joint(pair.left, names, context=f"{manifest.name} facing.left"),
        )
        for pair in manifest.facing
    )
    feet = tuple(
        resolve_joint(joint, names, context=f"{manifest.name} foot_joints")
        for joint in manifest.foot_joints
    )
    return ResolvedSkeleton(manifest=manifest, facing_indices=facing, foot_indices=feet)


#: The contact thresholds of every shipped dataset.
DEFAULT_CONTACT = {"max_height": 0.30, "max_speed": 0.044721359549995794}


def contact_defaults(contact: Mapping | None) -> dict:
    """A dataset's ``labels.contact`` as `SkeletonManifest.load` defaults."""
    if contact is None:
        return {}
    if dataclasses.is_dataclass(contact):
        contact = dataclasses.asdict(contact)
    return {"contact": dict(contact)}
