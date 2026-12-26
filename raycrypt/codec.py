"""Deterministic ray tracer and analytical unfolded-box message codec.

Notes on exact geometric encoding:
- Inside a rectangular specular box, each bounce unfolds into a straight line
  crossing an infinite lattice of mirrored copies. Along any single axis,
  consecutive hits MUST alternate between opposite faces (e.g., top/bottom).
- For any sequence realizable by a single straight line in the unfolded
  lattice, `_solve_unfolded_ray` computes a maximum-clearance `(origin,
  direction)` pair via exact single-phase Simplex (Bland's rule), keeping the
  ray as far away from edges, corners, and starting walls as possible.
- For arbitrary strings that violate single-ray billiard constraints (such as
  repeated consecutive symbols, non-alternating face pairs, or mixed
  inside/outside symbols), `encode_message` greedily segments the message into
  the minimal-count sequence of exact rays and round-trip verifies every
  segment against `trace_ray`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Sequence

from .geometry import (
    AxisAlignedBox,
    PrecisionBackend,
    intersect_ray_box,
    reflect_vector,
    refract_vector,
)
from .schema import (
    SUPPORTED_MODES,
    SUPPORTED_PRECISIONS,
    FaceConfig,
    Scalar,
    SceneConfig,
    ValidationError,
    Vec3Like,
)

# Max chunk length tested per greedy single-ray solve.
_MAX_SINGLE_RAY_CHUNK = 24
# Upper bound on per-axis period b_j in the normalized LP to keep velocity well-conditioned.
_LP_MAX_PERIOD = 10.0


@dataclass(frozen=True)
class BounceRecord:
    """Single ray-surface interaction emitted by `trace_ray`."""

    index: int
    face_id: str
    side: str
    symbol: str
    event: str
    point: Vec3Like
    incoming_direction: Vec3Like
    outgoing_direction: Vec3Like | None
    normal: tuple[int, int, int]
    distance: Scalar
    corner_or_edge: bool
    grazing: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "face_id": self.face_id,
            "side": self.side,
            "symbol": self.symbol,
            "event": self.event,
            "point": [_json_num(v) for v in self.point],
            "incoming_direction": [_json_num(v) for v in self.incoming_direction],
            "outgoing_direction": (
                [_json_num(v) for v in self.outgoing_direction]
                if self.outgoing_direction is not None
                else None
            ),
            "normal": list(self.normal),
            "distance": _json_num(self.distance),
            "corner_or_edge": self.corner_or_edge,
            "grazing": self.grazing,
        }


@dataclass(frozen=True)
class TraceResult:
    """Complete deterministic output of tracing one ray through a scene."""

    bounces: tuple[BounceRecord, ...]
    symbols: str
    precision: str
    interaction_mode: str
    final_origin: Vec3Like
    final_direction: Vec3Like
    escaped: bool
    stopped_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": self.symbols,
            "precision": self.precision,
            "interaction_mode": self.interaction_mode,
            "escaped": self.escaped,
            "stopped_reason": self.stopped_reason,
            "final_origin": [_json_num(v) for v in self.final_origin],
            "final_direction": [_json_num(v) for v in self.final_direction],
            "bounce_count": len(self.bounces),
            "bounces": [b.to_dict() for b in self.bounces],
        }


@dataclass(frozen=True)
class RaySegment:
    """A single ray specification encoding one or more dictionary symbols."""

    origin: Vec3Like
    direction: Vec3Like
    max_bounces: int
    interaction_mode: str = "reflect"
    expected_symbols: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "origin": [_json_num(v) for v in self.origin],
            "direction": [_json_num(v) for v in self.direction],
            "max_bounces": self.max_bounces,
            "interaction_mode": self.interaction_mode,
        }
        if self.expected_symbols:
            data["expected_symbols"] = self.expected_symbols
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], precision: str) -> "RaySegment":
        b = PrecisionBackend.for_name(precision)
        origin_raw = data.get("origin")
        dir_raw = data.get("direction")
        if not isinstance(origin_raw, (list, tuple)) or len(origin_raw) != 3:
            raise ValidationError("ray segment origin must be a 3-element list")
        if not isinstance(dir_raw, (list, tuple)) or len(dir_raw) != 3:
            raise ValidationError("ray segment direction must be a 3-element list")
        max_bounces = data.get("max_bounces", 1)
        if isinstance(max_bounces, bool) or not isinstance(max_bounces, int) or max_bounces < 1:
            raise ValidationError("ray segment max_bounces must be an integer >= 1")
        mode = data.get("interaction_mode", "reflect")
        if mode not in SUPPORTED_MODES:
            raise ValidationError(f"unsupported ray segment interaction_mode: {mode!r}")
        expected = data.get("expected_symbols", "")
        if not isinstance(expected, str):
            raise ValidationError("ray segment expected_symbols must be a string")
        return cls(
            origin=(b.cast(origin_raw[0]), b.cast(origin_raw[1]), b.cast(origin_raw[2])),
            direction=(b.cast(dir_raw[0]), b.cast(dir_raw[1]), b.cast(dir_raw[2])),
            max_bounces=max_bounces,
            interaction_mode=mode,
            expected_symbols=expected,
        )


@dataclass(frozen=True)
class EncodedMessage:
    """Analytical ray representation of a symbol sequence."""

    message: str
    rays: tuple[RaySegment, ...]
    precision: str
    interaction_mode: str
    single_ray: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "precision": self.precision,
            "interaction_mode": self.interaction_mode,
            "single_ray": self.single_ray,
            "ray_count": len(self.rays),
            "rays": [r.to_dict() for r in self.rays],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EncodedMessage":
        if not isinstance(data, Mapping):
            raise ValidationError("encoded payload must be a JSON object")
        message = data.get("message", "")
        if not isinstance(message, str):
            raise ValidationError("encoded payload 'message' must be a string")
        precision = data.get("precision", "float64")
        if precision not in SUPPORTED_PRECISIONS:
            raise ValidationError(f"unsupported precision in encoded payload: {precision!r}")
        mode = data.get("interaction_mode", "reflect")
        if mode not in SUPPORTED_MODES:
            raise ValidationError(f"unsupported interaction_mode in encoded payload: {mode!r}")
        rays_raw = data.get("rays")
        if not isinstance(rays_raw, list):
            raise ValidationError("encoded payload 'rays' must be a list")
        rays = tuple(RaySegment.from_dict(item, precision) for item in rays_raw)
        return cls(
            message=message,
            rays=rays,
            precision=precision,
            interaction_mode=mode,
            single_ray=len(rays) == 1,
        )


def _json_num(value: Scalar) -> float | str:
    return str(value) if isinstance(value, Decimal) else float(value)


def _box_from_scene(scene: SceneConfig) -> AxisAlignedBox:
    g = scene.geometry
    return AxisAlignedBox(center=g.center, width=g.width, height=g.height, depth=g.depth)


def _normal_to_face_map(scene: SceneConfig) -> dict[tuple[int, int, int], FaceConfig]:
    return {face.normal: face for face in scene.faces}


def trace_ray(
    scene: SceneConfig,
    *,
    origin: Vec3Like | None = None,
    direction: Vec3Like | None = None,
    max_bounces: int | None = None,
    interaction_mode: str | None = None,
    precision: str | None = None,
    ior_outside: Scalar | None = None,
    ior_inside: Scalar | None = None,
) -> TraceResult:
    """Trace a single ray deterministically through the scene's box geometry."""
    prec = precision or scene.laser_settings.precision
    mode = interaction_mode or scene.laser_settings.interaction_mode
    if mode not in SUPPORTED_MODES:
        raise ValidationError(f"Unsupported interaction_mode: {mode!r}")
    limit = max_bounces if max_bounces is not None else scene.laser_settings.max_bounces
    if isinstance(limit, bool) or limit < 1:
        raise ValidationError("max_bounces must be an integer >= 1")

    backend = PrecisionBackend.for_name(prec)
    box = _box_from_scene(scene)
    face_map = _normal_to_face_map(scene)

    n_out = backend.cast(
        ior_outside if ior_outside is not None else scene.laser_settings.ior_outside
    )
    n_in = backend.cast(
        ior_inside if ior_inside is not None else scene.laser_settings.ior_inside
    )
    if n_out < backend.one or n_in < backend.one:
        raise ValidationError("refractive indices must be >= 1.0")

    curr_origin = backend.cast_vec(
        origin if origin is not None else scene.laser_settings.origin
    )
    curr_dir = backend.normalize(
        backend.cast_vec(direction if direction is not None else scene.laser_settings.direction)
    )

    loc = box.point_location(curr_origin, backend)
    inside_state: bool | None
    if loc == "inside":
        inside_state = True
    elif loc == "outside":
        inside_state = False
    else:
        inside_state = None

    bounces: list[BounceRecord] = []
    symbols: list[str] = []
    escaped = False
    stopped_reason = "max_bounces"

    for bounce_idx in range(1, limit + 1):
        hit = intersect_ray_box(
            curr_origin,
            curr_dir,
            box,
            backend,
            inside_hint=inside_state,
        )
        if hit is None:
            if bounces:
                escaped = True
                stopped_reason = "escaped"
            else:
                stopped_reason = "miss"
            break

        assert isinstance(hit.outward_normal, tuple)
        out_normal: tuple[int, int, int] = (
            int(hit.outward_normal[0]),
            int(hit.outward_normal[1]),
            int(hit.outward_normal[2]),
        )
        face = face_map[out_normal]
        symbol = face.inside_value if hit.side == "inside" else face.outside_value
        n_vec = backend.cast_vec(out_normal)

        if mode == "reflect":
            next_dir = curr_dir
            for tied_n in hit.tied_normals or (out_normal,):
                next_dir = reflect_vector(next_dir, backend.cast_vec(tied_n), backend)
            event = "reflect"
            next_inside = hit.side == "inside"
        elif mode == "enter_and_reflect":
            if hit.side == "outside":
                next_dir = curr_dir
                event = "enter"
                next_inside = True
            else:
                next_dir = curr_dir
                for tied_n in hit.tied_normals or (out_normal,):
                    next_dir = reflect_vector(next_dir, backend.cast_vec(tied_n), backend)
                event = "reflect"
                next_inside = True
        else:  # "refract"
            if hit.side == "outside":
                next_dir, is_tir = refract_vector(curr_dir, n_vec, n_out, n_in, backend)
                if is_tir:
                    event = "tir"
                    next_inside = False
                else:
                    event = "refract"
                    next_inside = True
            else:
                next_dir, is_tir = refract_vector(curr_dir, n_vec, n_in, n_out, backend)
                if is_tir:
                    if hit.corner_or_edge and hit.tied_normals:
                        next_dir = curr_dir
                        for tied_n in hit.tied_normals:
                            next_dir = reflect_vector(next_dir, backend.cast_vec(tied_n), backend)
                    event = "tir"
                    next_inside = True
                else:
                    event = "refract"
                    next_inside = False

        bounces.append(
            BounceRecord(
                index=bounce_idx,
                face_id=face.id,
                side=hit.side,
                symbol=symbol,
                event=event,
                point=hit.point,
                incoming_direction=curr_dir,
                outgoing_direction=next_dir,
                normal=out_normal,
                distance=hit.t,
                corner_or_edge=hit.corner_or_edge,
                grazing=hit.grazing,
            )
        )
        symbols.append(symbol)

        curr_origin = hit.point
        curr_dir = next_dir
        inside_state = next_inside

    return TraceResult(
        bounces=tuple(bounces),
        symbols="".join(symbols),
        precision=prec,
        interaction_mode=mode,
        final_origin=curr_origin,
        final_direction=curr_dir,
        escaped=escaped,
        stopped_reason=stopped_reason,
    )


def _normal_axis_and_sign(normal: tuple[int, int, int]) -> tuple[int, int]:
    for axis in range(3):
        if normal[axis] != 0:
            return axis, normal[axis]
    raise ValueError(f"Invalid normal: {normal!r}")


def _simplex_max(
    c: list[float],
    a_rows: list[list[float]],
    b_rhs: list[float],
    *,
    max_iter: int = 500,
) -> list[float] | None:
    """Single-phase Simplex maximizing c^T x subject to A x <= b, x >= 0 (b >= 0).

    Uses Bland's anti-cycling rule for deterministic termination on degenerate
    systems with zero RHS entries.
    """
    m = len(a_rows)
    n = len(c)
    total_vars = n + m

    # Build tableau with objective row at index m:
    # maximize c^T x  <=>  z - c^T x = 0
    tableau: list[list[float]] = []
    for i in range(m):
        row = list(a_rows[i]) + [0.0] * m + [b_rhs[i]]
        row[n + i] = 1.0
        tableau.append(row)
    obj_row = [-cj for cj in c] + [0.0] * m + [0.0]
    tableau.append(obj_row)
    basis = [n + i for i in range(m)]

    tol = 1e-12
    for _ in range(max_iter):
        # Bland's rule: smallest variable index with negative reduced cost.
        enter = -1
        for j in range(total_vars):
            if tableau[m][j] < -tol:
                enter = j
                break
        if enter == -1:
            break

        # Minimum ratio test; break ties by smallest basis variable index.
        leave = -1
        best_ratio = 0.0
        for i in range(m):
            aij = tableau[i][enter]
            if aij > tol:
                ratio = tableau[i][total_vars] / aij
                if leave == -1 or ratio < best_ratio - tol:
                    best_ratio = ratio
                    leave = i
                elif abs(ratio - best_ratio) <= tol and basis[i] < basis[leave]:
                    leave = i
        if leave == -1:
            return None  # Unbounded

        pivot = tableau[leave][enter]
        pivot_row = tableau[leave]
        inv_pivot = 1.0 / pivot
        for j in range(total_vars + 1):
            pivot_row[j] *= inv_pivot

        for i in range(m + 1):
            if i == leave:
                continue
            factor = tableau[i][enter]
            if abs(factor) > 0.0:
                row = tableau[i]
                for j in range(total_vars + 1):
                    row[j] -= factor * pivot_row[j]
        basis[leave] = enter

    solution = [0.0] * n
    for i in range(m):
        if basis[i] < n:
            solution[basis[i]] = tableau[i][total_vars]
    return solution


def _solve_unfolded_ray(
    faces: Sequence[FaceConfig],
    scene: SceneConfig,
    precision: str,
) -> tuple[Vec3Like, Vec3Like] | None:
    """Solve analytically for an interior `(origin, direction)` hitting `faces` in order.

    Returns `None` if no single specular billiard ray inside the box can
    realize the given sequence with positive clearance.
    """
    k = len(faces)
    if k == 0:
        return None

    backend = PrecisionBackend.for_name(precision)
    box = _box_from_scene(scene)
    min_c, max_c = box.bounds(backend)
    extents = (
        backend.cast(scene.geometry.width),
        backend.cast(scene.geometry.height),
        backend.cast(scene.geometry.depth),
    )

    # Single bounce inside: start at exact box center and aim straight at the face.
    if k == 1:
        axis, sign = _normal_axis_and_sign(faces[0].normal)
        origin = backend.cast_vec(scene.geometry.center)
        d = [backend.zero, backend.zero, backend.zero]
        d[axis] = backend.cast(sign)
        return origin, (d[0], d[1], d[2])

    # Check per-axis alternation rule and record hit occurrences.
    axis_signs: dict[int, list[int]] = {}
    hit_specs: list[tuple[int, int]] = []  # (axis, occurrence_index)
    for face in faces:
        axis, sign = _normal_axis_and_sign(face.normal)
        occs = axis_signs.setdefault(axis, [])
        if occs and occs[-1] == sign:
            return None  # Consecutive hits on the same axis must alternate opposite faces.
        hit_specs.append((axis, len(occs)))
        occs.append(sign)

    active_axes = sorted(axis_signs)
    axis_to_slot = {axis: slot for slot, axis in enumerate(active_axes)}
    num_active = len(active_axes)
    # Variables: [delta, u_0, b_0, ..., u_{m-1}, b_{m-1}]
    num_vars = 1 + 2 * num_active
    u_idx = [1 + 2 * s for s in range(num_active)]
    b_idx = [2 + 2 * s for s in range(num_active)]

    a_rows: list[list[float]] = []
    b_rhs: list[float] = []

    def add_le(coeffs: list[float], rhs: float) -> None:
        a_rows.append(coeffs)
        b_rhs.append(rhs)

    def hit_coeffs(hit_pos: int) -> list[float]:
        axis, occ = hit_specs[hit_pos]
        slot = axis_to_slot[axis]
        row = [0.0] * num_vars
        row[u_idx[slot]] = 1.0
        row[b_idx[slot]] = float(occ)
        return row

    # Origin strictly inside every active slab: u_s >= delta, b_s - u_s >= delta.
    for slot in range(num_active):
        r1 = [0.0] * num_vars
        r1[0] = 1.0
        r1[u_idx[slot]] = -1.0
        add_le(r1, 0.0)

        r2 = [0.0] * num_vars
        r2[0] = 1.0
        r2[u_idx[slot]] = 1.0
        r2[b_idx[slot]] = -1.0
        add_le(r2, 0.0)

        # Keep period bounded so axis velocity remains non-degenerate.
        r3 = [0.0] * num_vars
        r3[b_idx[slot]] = 1.0
        add_le(r3, _LP_MAX_PERIOD)

    # Strict chronological ordering: t_{r+1} - t_r >= delta.
    for r in range(k - 1):
        tr = hit_coeffs(r)
        tr1 = hit_coeffs(r + 1)
        row = [tr[j] - tr1[j] for j in range(num_vars)]
        row[0] += 1.0
        add_le(row, 0.0)

    # No extra hit from any active axis before t_{k-1}.
    t_last = hit_coeffs(k - 1)
    for slot, axis in enumerate(active_axes):
        count = len(axis_signs[axis])
        row = list(t_last)
        row[u_idx[slot]] -= 1.0
        row[b_idx[slot]] -= float(count)
        row[0] += 1.0
        add_le(row, 0.0)

    # Normalization: t_{k-1} <= 1.0
    add_le(t_last, 1.0)

    c = [0.0] * num_vars
    c[0] = 1.0  # Maximize minimum clearance delta

    sol = _simplex_max(c, a_rows, b_rhs)
    if sol is None:
        return None
    delta = sol[0]
    if delta <= 1e-5:
        return None

    # Map normalized (u, b) back into exact scene coordinates.
    origin_list = list(backend.cast_vec(scene.geometry.center))
    dir_list = [backend.zero, backend.zero, backend.zero]
    for slot, axis in enumerate(active_axes):
        u_val = sol[u_idx[slot]]
        b_val = sol[b_idx[slot]]
        if u_val <= 1e-7 or b_val <= u_val + 1e-7:
            return None
        first_sign = axis_signs[axis][0]
        u_s = backend.cast(u_val)
        b_s = backend.cast(b_val)
        length = extents[axis]
        # Normalized position ratio along axis toward the first hit face.
        frac = backend.div(u_s, b_s)
        offset = backend.mul(frac, length)
        if first_sign > 0:
            origin_list[axis] = backend.sub(max_c[axis], offset)
            dir_list[axis] = backend.div(length, b_s)
        else:
            origin_list[axis] = backend.add(min_c[axis], offset)
            dir_list[axis] = backend.sub(backend.zero, backend.div(length, b_s))

    origin = (origin_list[0], origin_list[1], origin_list[2])
    direction = backend.normalize((dir_list[0], dir_list[1], dir_list[2]))
    return origin, direction


def _outside_single_ray(
    face: FaceConfig,
    scene: SceneConfig,
    precision: str,
) -> tuple[Vec3Like, Vec3Like]:
    """Construct an exact 1-bounce exterior ray hitting `face` at its center."""
    backend = PrecisionBackend.for_name(precision)
    extents = (
        backend.cast(scene.geometry.width),
        backend.cast(scene.geometry.height),
        backend.cast(scene.geometry.depth),
    )
    axis, sign = _normal_axis_and_sign(face.normal)
    half_ext = backend.mul(extents[axis], backend.half)
    standoff = max(extents[0], extents[1], extents[2])  # type: ignore[type-var]
    center = list(backend.cast_vec(scene.geometry.center))
    center[axis] = backend.add(
        center[axis],
        backend.mul(backend.cast(sign), backend.add(half_ext, standoff)),
    )
    d = [backend.zero, backend.zero, backend.zero]
    d[axis] = backend.cast(-sign)
    return (center[0], center[1], center[2]), (d[0], d[1], d[2])


def encode_message(
    message: str,
    scene: SceneConfig,
    *,
    precision: str | None = None,
) -> EncodedMessage:
    """Encode an arbitrary string over the scene's 12-symbol dictionary into exact rays.

    Uses analytical unfolded-box ray aiming for maximum-length feasible
    interior runs and exact exterior 1-bounce rays for `outside_value` symbols.
    Every generated ray segment is round-trip verified with `trace_ray`.
    """
    if not isinstance(message, str):
        raise ValidationError("message must be a string")
    prec = precision or scene.laser_settings.precision
    if prec not in SUPPORTED_PRECISIONS:
        raise ValidationError(f"unsupported precision: {prec!r}")

    sym_map = scene.symbol_map()
    for idx, ch in enumerate(message):
        if ch not in sym_map:
            allowed = "".join(sorted(sym_map))
            raise ValidationError(
                f"symbol {ch!r} at index {idx} is not in incident_dictionary (allowed: {allowed!r})"
            )

    if not message:
        return EncodedMessage(
            message="",
            rays=(),
            precision=prec,
            interaction_mode="reflect",
            single_ray=False,
        )

    segments: list[RaySegment] = []
    pos = 0
    total = len(message)

    while pos < total:
        face, side = sym_map[message[pos]]
        if side == "outside":
            origin, direction = _outside_single_ray(face, scene, prec)
            seg = RaySegment(
                origin=origin,
                direction=direction,
                max_bounces=1,
                interaction_mode="reflect",
                expected_symbols=message[pos],
            )
            check = trace_ray(
                scene,
                origin=seg.origin,
                direction=seg.direction,
                max_bounces=seg.max_bounces,
                interaction_mode=seg.interaction_mode,
                precision=prec,
            )
            if check.symbols != seg.expected_symbols:
                raise RuntimeError(
                    f"Encode round-trip verification failed for {seg.expected_symbols!r}: got {check.symbols!r}"
                )
            segments.append(seg)
            pos += 1
            continue

        # Collect contiguous run of inside_value symbols.
        run_end = pos
        while (
            run_end < total
            and run_end - pos < _MAX_SINGLE_RAY_CHUNK
            and sym_map[message[run_end]][1] == "inside"
        ):
            run_end += 1
        run_len = run_end - pos

        best_seg: RaySegment | None = None
        for length in range(1, run_len + 1):
            chunk = message[pos : pos + length]
            chunk_faces = [sym_map[ch][0] for ch in chunk]
            solved = _solve_unfolded_ray(chunk_faces, scene, prec)
            if solved is None:
                break
            origin, direction = solved
            check = trace_ray(
                scene,
                origin=origin,
                direction=direction,
                max_bounces=length,
                interaction_mode="reflect",
                precision=prec,
            )
            if check.symbols != chunk:
                break
            best_seg = RaySegment(
                origin=origin,
                direction=direction,
                max_bounces=length,
                interaction_mode="reflect",
                expected_symbols=chunk,
            )

        if best_seg is None:
            raise RuntimeError(f"Failed to encode symbol {message[pos]!r} at index {pos}")
        segments.append(best_seg)
        pos += best_seg.max_bounces

    return EncodedMessage(
        message=message,
        rays=tuple(segments),
        precision=prec,
        interaction_mode="reflect",
        single_ray=len(segments) == 1,
    )


def decode_rays(
    rays: Sequence[RaySegment],
    scene: SceneConfig,
    *,
    precision: str | None = None,
) -> str:
    """Decode a sequence of `RaySegment` objects back into a symbol string."""
    prec = precision or scene.laser_settings.precision
    parts: list[str] = []
    for seg in rays:
        result = trace_ray(
            scene,
            origin=seg.origin,
            direction=seg.direction,
            max_bounces=seg.max_bounces,
            interaction_mode=seg.interaction_mode,
            precision=prec,
        )
        parts.append(result.symbols)
    return "".join(parts)
