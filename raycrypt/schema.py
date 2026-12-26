"""Schema validation and scene configuration models for RayCrypt.

Backwards-compatible with the original `schema.json` layout containing
`metadata`, `geometry`, `laser_settings`, and `incident_dictionary`.
Supports both `float64` and high-precision `decimal128` modes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping

SUPPORTED_SHAPES = frozenset({"cube", "box"})
SUPPORTED_PRECISIONS = frozenset({"float64", "decimal128"})
SUPPORTED_MODES = frozenset({"reflect", "refract", "enter_and_reflect"})

CANONICAL_NORMALS: dict[tuple[int, int, int], str] = {
    (0, 1, 0): "+y",
    (0, -1, 0): "-y",
    (0, 0, 1): "+z",
    (0, 0, -1): "-z",
    (-1, 0, 0): "-x",
    (1, 0, 0): "+x",
}

Scalar = float | Decimal
Vec3Like = tuple[Scalar, Scalar, Scalar]


class ValidationError(ValueError):
    """Raised when a RayCrypt scene configuration or message fails validation."""

    def __init__(self, message: str, path: str | None = None) -> None:
        self.path = path
        full = f"{path}: {message}" if path else message
        super().__init__(full)


@dataclass(frozen=True)
class MetadataConfig:
    project: str
    encoding: str
    version: str
    author: str


@dataclass(frozen=True)
class GeometryConfig:
    shape: str
    width: Scalar
    height: Scalar
    depth: Scalar
    center: Vec3Like


@dataclass(frozen=True)
class LaserSettings:
    origin: Vec3Like
    direction: Vec3Like
    max_bounces: int
    precision: str
    interaction_mode: str = "reflect"
    ior_outside: Scalar = 1.0
    ior_inside: Scalar = 1.5


@dataclass(frozen=True)
class FaceConfig:
    id: str
    normal: tuple[int, int, int]
    inside_value: str
    outside_value: str


@dataclass(frozen=True)
class SceneConfig:
    metadata: MetadataConfig
    geometry: GeometryConfig
    laser_settings: LaserSettings
    faces: tuple[FaceConfig, ...]

    def face_by_id(self, face_id: str) -> FaceConfig:
        for face in self.faces:
            if face.id == face_id:
                return face
        raise KeyError(f"Unknown face id: {face_id!r}")

    def face_by_normal(self, normal: tuple[int, int, int]) -> FaceConfig:
        for face in self.faces:
            if face.normal == normal:
                return face
        raise KeyError(f"Unknown face normal: {normal!r}")

    def symbol_map(self) -> dict[str, tuple[FaceConfig, str]]:
        """Map each dictionary symbol to `(face, side)` where side is 'inside' or 'outside'."""
        mapping: dict[str, tuple[FaceConfig, str]] = {}
        for face in self.faces:
            mapping[face.inside_value] = (face, "inside")
            mapping[face.outside_value] = (face, "outside")
        return mapping

    def to_dict(self) -> dict[str, Any]:
        """Serialize back into a JSON-compatible dictionary."""

        def _num(value: Scalar) -> float | str:
            return str(value) if isinstance(value, Decimal) else float(value)

        return {
            "metadata": {
                "project": self.metadata.project,
                "encoding": self.metadata.encoding,
                "version": self.metadata.version,
                "author": self.metadata.author,
            },
            "geometry": {
                "shape": self.geometry.shape,
                "dimensions": {
                    "width": _num(self.geometry.width),
                    "height": _num(self.geometry.height),
                    "depth": _num(self.geometry.depth),
                },
                "center": [_num(v) for v in self.geometry.center],
            },
            "laser_settings": {
                "origin": [_num(v) for v in self.laser_settings.origin],
                "direction": [_num(v) for v in self.laser_settings.direction],
                "max_bounces": self.laser_settings.max_bounces,
                "precision": self.laser_settings.precision,
                "interaction_mode": self.laser_settings.interaction_mode,
                "ior_outside": _num(self.laser_settings.ior_outside),
                "ior_inside": _num(self.laser_settings.ior_inside),
            },
            "incident_dictionary": {
                "faces": [
                    {
                        "id": face.id,
                        "normal": list(face.normal),
                        "inside_value": face.inside_value,
                        "outside_value": face.outside_value,
                    }
                    for face in self.faces
                ]
            },
        }


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError("expected a JSON object", path)
    return value


def _require_nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("expected a non-empty string", path)
    return value


def _parse_scalar(value: Any, precision: str, path: str) -> Scalar:
    if isinstance(value, bool):
        raise ValidationError("expected a finite number, got boolean", path)
    if precision == "decimal128":
        if isinstance(value, Decimal):
            if not value.is_finite():
                raise ValidationError("expected a finite decimal number", path)
            return value
        if isinstance(value, int):
            return Decimal(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValidationError("expected a finite number", path)
            return Decimal(str(value))
        if isinstance(value, str):
            try:
                dec = Decimal(value)
            except InvalidOperation as exc:
                raise ValidationError(f"invalid decimal string: {value!r}", path) from exc
            if not dec.is_finite():
                raise ValidationError("expected a finite decimal number", path)
            return dec
        raise ValidationError("expected a finite number or decimal string", path)

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValidationError("expected a finite number", path)
        result = float(value)
    elif isinstance(value, (int, float)):
        result = float(value)
    else:
        raise ValidationError("expected a finite number", path)
    if not math.isfinite(result):
        raise ValidationError("expected a finite number", path)
    return result


def _parse_vec3(value: Any, precision: str, path: str) -> Vec3Like:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValidationError("expected a 3-element numeric vector", path)
    return (
        _parse_scalar(value[0], precision, f"{path}[0]"),
        _parse_scalar(value[1], precision, f"{path}[1]"),
        _parse_scalar(value[2], precision, f"{path}[2]"),
    )


def _require_positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool):
        raise ValidationError("expected a positive integer, got boolean", path)
    if isinstance(value, Decimal):
        if not value.is_finite() or value != int(value):
            raise ValidationError("expected a positive integer", path)
        value = int(value)
    if not isinstance(value, int) or value < 1:
        raise ValidationError("expected an integer >= 1", path)
    return value


def _require_key(mapping: Mapping[str, Any], key: str, parent_path: str) -> Any:
    if key not in mapping:
        path = f"{parent_path}.{key}" if parent_path else key
        raise ValidationError("missing required field", path)
    return mapping[key]


def _validate_normal(value: Any, path: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValidationError("expected a 3-element axis-aligned unit normal", path)
    components: list[int] = []
    for idx, raw in enumerate(value):
        if isinstance(raw, bool):
            raise ValidationError("boolean is not a valid normal component", f"{path}[{idx}]")
        if isinstance(raw, Decimal):
            if not raw.is_finite() or raw not in (Decimal(-1), Decimal(0), Decimal(1)):
                raise ValidationError("normal components must be -1, 0, or 1", f"{path}[{idx}]")
            components.append(int(raw))
        elif isinstance(raw, (int, float)):
            if not math.isfinite(raw) or raw not in (-1, 0, 1):
                raise ValidationError("normal components must be -1, 0, or 1", f"{path}[{idx}]")
            components.append(int(raw))
        else:
            raise ValidationError("expected numeric normal component", f"{path}[{idx}]")
    normal = (components[0], components[1], components[2])
    if normal not in CANONICAL_NORMALS:
        raise ValidationError(
            f"normal {list(normal)} must be a canonical axis-aligned unit vector",
            path,
        )
    return normal


def validate_scene(
    data: Mapping[str, Any],
    *,
    precision_override: str | None = None,
) -> SceneConfig:
    """Validate a parsed scene dictionary and return a typed `SceneConfig`."""
    root = _require_mapping(data, "")

    laser_raw = _require_mapping(_require_key(root, "laser_settings", ""), "laser_settings")
    raw_precision = (
        precision_override
        if precision_override is not None
        else laser_raw.get("precision", None)
    )
    if raw_precision is None:
        raise ValidationError("missing required field", "laser_settings.precision")
    if not isinstance(raw_precision, str) or raw_precision not in SUPPORTED_PRECISIONS:
        raise ValidationError(
            f"unsupported precision {raw_precision!r}; expected one of {sorted(SUPPORTED_PRECISIONS)}",
            "laser_settings.precision",
        )
    precision = raw_precision

    meta_raw = _require_mapping(_require_key(root, "metadata", ""), "metadata")
    metadata = MetadataConfig(
        project=_require_nonempty_str(_require_key(meta_raw, "project", "metadata"), "metadata.project"),
        encoding=_require_nonempty_str(_require_key(meta_raw, "encoding", "metadata"), "metadata.encoding"),
        version=_require_nonempty_str(_require_key(meta_raw, "version", "metadata"), "metadata.version"),
        author=_require_nonempty_str(_require_key(meta_raw, "author", "metadata"), "metadata.author"),
    )

    geom_raw = _require_mapping(_require_key(root, "geometry", ""), "geometry")
    shape = _require_nonempty_str(_require_key(geom_raw, "shape", "geometry"), "geometry.shape").lower()
    if shape not in SUPPORTED_SHAPES:
        raise ValidationError(
            f"unsupported shape {shape!r}; expected one of {sorted(SUPPORTED_SHAPES)}",
            "geometry.shape",
        )
    dims_raw = _require_mapping(_require_key(geom_raw, "dimensions", "geometry"), "geometry.dimensions")
    width = _parse_scalar(_require_key(dims_raw, "width", "geometry.dimensions"), precision, "geometry.dimensions.width")
    height = _parse_scalar(_require_key(dims_raw, "height", "geometry.dimensions"), precision, "geometry.dimensions.height")
    depth = _parse_scalar(_require_key(dims_raw, "depth", "geometry.dimensions"), precision, "geometry.dimensions.depth")
    zero: Scalar = Decimal(0) if precision == "decimal128" else 0.0
    for dim_name, dim_val in (("width", width), ("height", height), ("depth", depth)):
        if dim_val <= zero:
            raise ValidationError("dimension must be strictly positive", f"geometry.dimensions.{dim_name}")
    center = _parse_vec3(_require_key(geom_raw, "center", "geometry"), precision, "geometry.center")
    geometry = GeometryConfig(shape=shape, width=width, height=height, depth=depth, center=center)

    origin = _parse_vec3(_require_key(laser_raw, "origin", "laser_settings"), precision, "laser_settings.origin")
    direction = _parse_vec3(_require_key(laser_raw, "direction", "laser_settings"), precision, "laser_settings.direction")
    if direction[0] == zero and direction[1] == zero and direction[2] == zero:
        raise ValidationError("direction must be a non-zero 3D vector", "laser_settings.direction")
    max_bounces = _require_positive_int(
        _require_key(laser_raw, "max_bounces", "laser_settings"),
        "laser_settings.max_bounces",
    )
    interaction_mode = laser_raw.get("interaction_mode", "reflect")
    if not isinstance(interaction_mode, str) or interaction_mode not in SUPPORTED_MODES:
        raise ValidationError(
            f"unsupported interaction_mode {interaction_mode!r}; expected one of {sorted(SUPPORTED_MODES)}",
            "laser_settings.interaction_mode",
        )
    one: Scalar = Decimal(1) if precision == "decimal128" else 1.0
    ior_outside = _parse_scalar(
        laser_raw.get("ior_outside", 1.0),
        precision,
        "laser_settings.ior_outside",
    )
    ior_inside = _parse_scalar(
        laser_raw.get("ior_inside", 1.5),
        precision,
        "laser_settings.ior_inside",
    )
    if ior_outside < one:
        raise ValidationError("refractive index must be >= 1.0", "laser_settings.ior_outside")
    if ior_inside < one:
        raise ValidationError("refractive index must be >= 1.0", "laser_settings.ior_inside")
    laser_settings = LaserSettings(
        origin=origin,
        direction=direction,
        max_bounces=max_bounces,
        precision=precision,
        interaction_mode=interaction_mode,
        ior_outside=ior_outside,
        ior_inside=ior_inside,
    )

    dict_raw = _require_mapping(_require_key(root, "incident_dictionary", ""), "incident_dictionary")
    faces_raw = _require_key(dict_raw, "faces", "incident_dictionary")
    if not isinstance(faces_raw, list) or len(faces_raw) != 6:
        raise ValidationError("expected exactly 6 face definitions", "incident_dictionary.faces")

    faces: list[FaceConfig] = []
    seen_ids: set[str] = set()
    seen_normals: set[tuple[int, int, int]] = set()
    seen_symbols: dict[str, str] = {}
    for idx, entry in enumerate(faces_raw):
        fpath = f"incident_dictionary.faces[{idx}]"
        face_raw = _require_mapping(entry, fpath)
        face_id = _require_nonempty_str(_require_key(face_raw, "id", fpath), f"{fpath}.id")
        if face_id in seen_ids:
            raise ValidationError(f"duplicate face id {face_id!r}", f"{fpath}.id")
        seen_ids.add(face_id)

        normal = _validate_normal(_require_key(face_raw, "normal", fpath), f"{fpath}.normal")
        if normal in seen_normals:
            raise ValidationError(f"duplicate face normal {list(normal)}", f"{fpath}.normal")
        seen_normals.add(normal)

        inside_val = _require_nonempty_str(
            _require_key(face_raw, "inside_value", fpath),
            f"{fpath}.inside_value",
        )
        outside_val = _require_nonempty_str(
            _require_key(face_raw, "outside_value", fpath),
            f"{fpath}.outside_value",
        )
        if inside_val in seen_symbols:
            raise ValidationError(
                f"duplicate symbol {inside_val!r} (already used by {seen_symbols[inside_val]})",
                f"{fpath}.inside_value",
            )
        seen_symbols[inside_val] = f"{face_id}.inside_value"
        if outside_val in seen_symbols:
            raise ValidationError(
                f"duplicate symbol {outside_val!r} (already used by {seen_symbols[outside_val]})",
                f"{fpath}.outside_value",
            )
        seen_symbols[outside_val] = f"{face_id}.outside_value"

        faces.append(
            FaceConfig(
                id=face_id,
                normal=normal,
                inside_value=inside_val,
                outside_value=outside_val,
            )
        )

    missing_normals = set(CANONICAL_NORMALS) - seen_normals
    if missing_normals:
        formatted = sorted(list(n) for n in missing_normals)
        raise ValidationError(
            f"missing canonical face normal(s): {formatted}",
            "incident_dictionary.faces",
        )

    return SceneConfig(
        metadata=metadata,
        geometry=geometry,
        laser_settings=laser_settings,
        faces=tuple(faces),
    )


def load_scene(
    path: str | Path,
    *,
    precision_override: str | None = None,
) -> SceneConfig:
    """Load and validate a JSON scene configuration file.

    Uses exact `Decimal` parsing so `decimal128` scenes never lose digits
    through intermediate binary floating-point conversion.
    """
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"could not read configuration file: {exc}", str(file_path)) from exc
    try:
        parsed = json.loads(raw_text, parse_float=Decimal, parse_int=Decimal)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON: {exc}", str(file_path)) from exc
    return validate_scene(parsed, precision_override=precision_override)
