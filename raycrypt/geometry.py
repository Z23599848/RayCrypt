"""Analytical 3D ray-plane and ray-box geometry with float64 / decimal128 precision.

Provides exact slab intersection, inside/outside normal orientation detection,
specular reflection, Snell's law refraction with total internal reflection (TIR)
fallback, and explicit corner/edge/grazing tolerance reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Literal

from .schema import Scalar, Vec3Like

DECIMAL128_PREC = 34
_DECIMAL_TRIG_PREC = 48

AXIS_NAMES = ("x", "y", "z")


@dataclass(frozen=True)
class PrecisionBackend:
    """Numeric operations and tolerances for a given precision mode."""

    name: str
    tol: Scalar
    tie_tol: Scalar
    grazing_tol: Scalar
    grazing_angle_tol: Scalar
    advance_eps: Scalar
    zero: Scalar
    one: Scalar
    two: Scalar
    half: Scalar

    @classmethod
    def for_name(cls, precision: str) -> "PrecisionBackend":
        if precision == "decimal128":
            return cls(
                name="decimal128",
                tol=Decimal("1e-24"),
                tie_tol=Decimal("1e-22"),
                grazing_tol=Decimal("1e-28"),
                grazing_angle_tol=Decimal("1e-12"),
                advance_eps=Decimal("1e-24"),
                zero=Decimal(0),
                one=Decimal(1),
                two=Decimal(2),
                half=Decimal("0.5"),
            )
        if precision == "float64":
            return cls(
                name="float64",
                tol=1e-9,
                tie_tol=1e-8,
                grazing_tol=1e-12,
                grazing_angle_tol=1e-9,
                advance_eps=1e-9,
                zero=0.0,
                one=1.0,
                two=2.0,
                half=0.5,
            )
        raise ValueError(f"Unsupported precision mode: {precision!r}")

    def cast(self, value: int | float | Decimal | str) -> Scalar:
        if self.name == "decimal128":
            if isinstance(value, Decimal):
                with localcontext() as ctx:
                    ctx.prec = DECIMAL128_PREC
                    return +value
            if isinstance(value, float):
                return Decimal(str(value))
            return Decimal(value)
        return float(value)

    def cast_vec(self, vec: Vec3Like | tuple[int, int, int]) -> Vec3Like:
        return (self.cast(vec[0]), self.cast(vec[1]), self.cast(vec[2]))

    def sqrt(self, value: Scalar) -> Scalar:
        if self.name == "decimal128":
            dval = self.cast(value)
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return dval.sqrt()  # type: ignore[union-attr]
        return math.sqrt(float(value))

    def abs(self, value: Scalar) -> Scalar:
        return abs(value)  # type: ignore[arg-type]

    def add(self, a: Scalar, b: Scalar) -> Scalar:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return self.cast(a) + self.cast(b)  # type: ignore[operator]
        return float(a) + float(b)

    def sub(self, a: Scalar, b: Scalar) -> Scalar:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return self.cast(a) - self.cast(b)  # type: ignore[operator]
        return float(a) - float(b)

    def mul(self, a: Scalar, b: Scalar) -> Scalar:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return self.cast(a) * self.cast(b)  # type: ignore[operator]
        return float(a) * float(b)

    def div(self, a: Scalar, b: Scalar) -> Scalar:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return self.cast(a) / self.cast(b)  # type: ignore[operator]
        return float(a) / float(b)

    def cos_sin(self, angle_rad: Scalar) -> tuple[Scalar, Scalar]:
        """Compute (cos(angle_rad), sin(angle_rad)) in the backend precision."""
        if self.name != "decimal128":
            rad = float(angle_rad)
            return math.cos(rad), math.sin(rad)

        x = Decimal(str(angle_rad)) if not isinstance(angle_rad, Decimal) else angle_rad
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_TRIG_PREC
            # Range reduction modulo 2*pi using high-precision pi.
            pi = _decimal_pi(_DECIMAL_TRIG_PREC)
            two_pi = 2 * pi
            if abs(x) > pi:
                k = int((x / two_pi).to_integral_value())
                x = x - k * two_pi
            x2 = x * x
            # Taylor series for cos(x)
            cos_sum = Decimal(1)
            term = Decimal(1)
            n = 1
            while True:
                term = -term * x2 / ((2 * n - 1) * (2 * n))
                if abs(term) < Decimal(10) ** (-(_DECIMAL_TRIG_PREC - 2)):
                    break
                cos_sum += term
                n += 1
            # Taylor series for sin(x)
            sin_sum = x
            term = x
            n = 1
            while True:
                term = -term * x2 / ((2 * n) * (2 * n + 1))
                if abs(term) < Decimal(10) ** (-(_DECIMAL_TRIG_PREC - 2)):
                    break
                sin_sum += term
                n += 1
        with localcontext() as ctx:
            ctx.prec = DECIMAL128_PREC
            return +cos_sum, +sin_sum

    def acos(self, value: Scalar) -> float:
        clamped = max(-1.0, min(1.0, float(value)))
        return math.acos(clamped)

    def dot(self, a: Vec3Like, b: Vec3Like) -> Scalar:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]  # type: ignore[operator]
        return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])

    def cross(self, a: Vec3Like, b: Vec3Like) -> Vec3Like:
        if self.name == "decimal128":
            with localcontext() as ctx:
                ctx.prec = DECIMAL128_PREC
                return (
                    a[1] * b[2] - a[2] * b[1],  # type: ignore[operator]
                    a[2] * b[0] - a[0] * b[2],  # type: ignore[operator]
                    a[0] * b[1] - a[1] * b[0],  # type: ignore[operator]
                )
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        bx, by, bz = float(b[0]), float(b[1]), float(b[2])
        return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)

    def vec_add(self, a: Vec3Like, b: Vec3Like) -> Vec3Like:
        return (self.add(a[0], b[0]), self.add(a[1], b[1]), self.add(a[2], b[2]))

    def vec_sub(self, a: Vec3Like, b: Vec3Like) -> Vec3Like:
        return (self.sub(a[0], b[0]), self.sub(a[1], b[1]), self.sub(a[2], b[2]))

    def vec_scale(self, a: Vec3Like, s: Scalar) -> Vec3Like:
        return (self.mul(a[0], s), self.mul(a[1], s), self.mul(a[2], s))

    def vec_norm(self, a: Vec3Like) -> Scalar:
        return self.sqrt(self.dot(a, a))

    def normalize(self, a: Vec3Like) -> Vec3Like:
        norm = self.vec_norm(a)
        if norm <= self.zero:
            raise ValueError("Cannot normalize a zero-length vector.")
        return (self.div(a[0], norm), self.div(a[1], norm), self.div(a[2], norm))

    def distance(self, a: Vec3Like, b: Vec3Like) -> float:
        diff = self.vec_sub(a, b)
        return float(self.vec_norm(diff))


def _decimal_pi(prec: int) -> Decimal:
    """Compute pi to `prec` digits via Machin's formula."""
    with localcontext() as ctx:
        ctx.prec = prec + 10

        def arctan_inv(n: int) -> Decimal:
            inv = Decimal(1) / Decimal(n)
            inv2 = inv * inv
            total = inv
            term = inv
            k = 1
            while True:
                term = -term * inv2
                add = term / (2 * k + 1)
                if abs(add) < Decimal(10) ** (-(prec + 6)):
                    break
                total += add
                k += 1
            return total

        pi = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    with localcontext() as ctx:
        ctx.prec = prec
        return +pi


@dataclass(frozen=True)
class Plane:
    """Infinite 3D plane defined by a point and a unit normal."""

    point: Vec3Like
    normal: Vec3Like
    face_id: str | None = None


@dataclass(frozen=True)
class AxisAlignedBox:
    """Axis-aligned 3D rectangular box matching `schema.json` conventions."""

    center: Vec3Like
    width: Scalar   # X extent
    height: Scalar  # Y extent
    depth: Scalar   # Z extent

    def bounds(self, backend: PrecisionBackend) -> tuple[Vec3Like, Vec3Like]:
        c = backend.cast_vec(self.center)
        hw = backend.mul(backend.cast(self.width), backend.half)
        hh = backend.mul(backend.cast(self.height), backend.half)
        hd = backend.mul(backend.cast(self.depth), backend.half)
        min_c = (backend.sub(c[0], hw), backend.sub(c[1], hh), backend.sub(c[2], hd))
        max_c = (backend.add(c[0], hw), backend.add(c[1], hh), backend.add(c[2], hd))
        return min_c, max_c

    def point_location(
        self,
        point: Vec3Like,
        backend: PrecisionBackend,
    ) -> Literal["inside", "outside", "boundary"]:
        min_c, max_c = self.bounds(backend)
        p = backend.cast_vec(point)
        on_boundary = False
        for axis in range(3):
            lo_gap = backend.sub(p[axis], min_c[axis])
            hi_gap = backend.sub(max_c[axis], p[axis])
            if lo_gap < -backend.tol or hi_gap < -backend.tol:
                return "outside"
            if backend.abs(lo_gap) <= backend.tol or backend.abs(hi_gap) <= backend.tol:
                on_boundary = True
        return "boundary" if on_boundary else "inside"


@dataclass(frozen=True)
class HitRecord:
    """Intersection details for a ray hitting a plane or box face."""

    t: Scalar
    point: Vec3Like
    outward_normal: tuple[int, int, int] | Vec3Like
    side: Literal["inside", "outside"]
    face_id: str | None = None
    corner_or_edge: bool = False
    tied_normals: tuple[tuple[int, int, int], ...] = ()
    grazing: bool = False


def intersect_ray_plane(
    origin: Vec3Like,
    direction: Vec3Like,
    plane: Plane,
    backend: PrecisionBackend | None = None,
    *,
    min_t: Scalar | None = None,
) -> HitRecord | None:
    """Intersect a ray with an infinite 3D plane."""
    b = backend or PrecisionBackend.for_name("float64")
    o = b.cast_vec(origin)
    d = b.normalize(b.cast_vec(direction))
    p0 = b.cast_vec(plane.point)
    n = b.normalize(b.cast_vec(plane.normal))

    denom = b.dot(d, n)
    if b.abs(denom) <= b.grazing_tol:
        return None
    t = b.div(b.dot(b.vec_sub(p0, o), n), denom)
    threshold = b.tol if min_t is None else b.cast(min_t)
    if t <= threshold:
        return None

    point = b.vec_add(o, b.vec_scale(d, t))
    side: Literal["inside", "outside"] = "outside" if denom < b.zero else "inside"
    grazing = b.abs(denom) <= b.grazing_angle_tol
    return HitRecord(
        t=t,
        point=point,
        outward_normal=n,
        side=side,
        face_id=plane.face_id,
        grazing=grazing,
    )


def _axis_normal(axis: int, sign: int) -> tuple[int, int, int]:
    if axis == 0:
        return (sign, 0, 0)
    if axis == 1:
        return (0, sign, 0)
    return (0, 0, sign)


def intersect_ray_box(
    origin: Vec3Like,
    direction: Vec3Like,
    box: AxisAlignedBox,
    backend: PrecisionBackend | None = None,
    *,
    inside_hint: bool | None = None,
) -> HitRecord | None:
    """Exact slab intersection solver for a ray and an axis-aligned box.

    Detects whether the ray approaches from outside (`side='outside'`) or
    travels inside the cavity (`side='inside'`). Tied slab intersections are
    reported deterministically in X -> Y -> Z order with `corner_or_edge=True`.
    """
    b = backend or PrecisionBackend.for_name("float64")
    o = b.cast_vec(origin)
    d = b.normalize(b.cast_vec(direction))
    min_c, max_c = box.bounds(b)

    if inside_hint is not None:
        is_inside = inside_hint
    else:
        loc = box.point_location(o, b)
        if loc == "inside":
            is_inside = True
        elif loc == "outside":
            is_inside = False
        else:
            # Boundary start: check whether direction moves strictly outward
            # through any boundary face.
            leaving = False
            for axis in range(3):
                if b.abs(b.sub(o[axis], min_c[axis])) <= b.tol and d[axis] < -b.grazing_tol:
                    leaving = True
                    break
                if b.abs(b.sub(o[axis], max_c[axis])) <= b.tol and d[axis] > b.grazing_tol:
                    leaving = True
                    break
            if leaving:
                return None
            is_inside = True

    t_near_per_axis: list[tuple[Scalar, int] | None] = [None, None, None]
    t_far_per_axis: list[tuple[Scalar, int] | None] = [None, None, None]
    grazing_on_face = False

    for axis in range(3):
        da = d[axis]
        oa = o[axis]
        lo = min_c[axis]
        hi = max_c[axis]

        if b.abs(da) <= b.grazing_tol:
            if oa < b.sub(lo, b.tol) or oa > b.add(hi, b.tol):
                return None
            if b.abs(b.sub(oa, lo)) <= b.tol or b.abs(b.sub(oa, hi)) <= b.tol:
                grazing_on_face = True
            continue

        t1 = b.div(b.sub(lo, oa), da)
        t2 = b.div(b.sub(hi, oa), da)
        if t1 <= t2:
            t_near_per_axis[axis] = (t1, -1)
            t_far_per_axis[axis] = (t2, 1)
        else:
            t_near_per_axis[axis] = (t2, 1)
            t_far_per_axis[axis] = (t1, -1)

    t_enter: Scalar | None = None
    for entry in t_near_per_axis:
        if entry is not None:
            if t_enter is None or entry[0] > t_enter:
                t_enter = entry[0]

    t_exit: Scalar | None = None
    for entry in t_far_per_axis:
        if entry is not None:
            if t_exit is None or entry[0] < t_exit:
                t_exit = entry[0]

    if t_exit is None or t_exit <= b.tol:
        return None

    if t_enter is not None and t_enter > b.add(t_exit, b.tol):
        return None

    if not is_inside:
        if t_enter is None or t_enter <= b.tol:
            return None
        t_hit = t_enter
        candidates = [
            (axis, entry[1])
            for axis, entry in enumerate(t_near_per_axis)
            if entry is not None and b.abs(b.sub(entry[0], t_hit)) <= b.tie_tol
        ]
        side: Literal["inside", "outside"] = "outside"
    else:
        t_hit = t_exit
        candidates = [
            (axis, entry[1])
            for axis, entry in enumerate(t_far_per_axis)
            if entry is not None and b.abs(b.sub(entry[0], t_hit)) <= b.tie_tol
        ]
        side = "inside"

    if not candidates:
        return None

    primary_axis, primary_sign = candidates[0]
    outward_normal = _axis_normal(primary_axis, primary_sign)
    tied_normals = tuple(_axis_normal(axis, sign) for axis, sign in candidates)
    corner_or_edge = len(candidates) > 1

    # Reconstruct hit point and snap hit axes directly onto exact slab planes
    # to prevent floating-point drift across multi-bounce traces.
    raw_pt = list(b.vec_add(o, b.vec_scale(d, t_hit)))
    snapped_axes = {axis: sign for axis, sign in candidates}
    for axis in range(3):
        if axis in snapped_axes:
            raw_pt[axis] = min_c[axis] if snapped_axes[axis] < 0 else max_c[axis]
        elif raw_pt[axis] < min_c[axis] and b.sub(min_c[axis], raw_pt[axis]) <= b.tol:
            raw_pt[axis] = min_c[axis]
        elif raw_pt[axis] > max_c[axis] and b.sub(raw_pt[axis], max_c[axis]) <= b.tol:
            raw_pt[axis] = max_c[axis]

    point: Vec3Like = (raw_pt[0], raw_pt[1], raw_pt[2])
    n_vec = b.cast_vec(outward_normal)
    grazing = grazing_on_face or (b.abs(b.dot(d, n_vec)) <= b.grazing_angle_tol)

    return HitRecord(
        t=t_hit,
        point=point,
        outward_normal=outward_normal,
        side=side,
        corner_or_edge=corner_or_edge,
        tied_normals=tied_normals,
        grazing=grazing,
    )


def reflect_vector(
    direction: Vec3Like,
    normal: Vec3Like | tuple[int, int, int],
    backend: PrecisionBackend | None = None,
) -> Vec3Like:
    """Compute the normalized specular reflection vector `r = d - 2*(d·n)*n`."""
    b = backend or PrecisionBackend.for_name("float64")
    d = b.normalize(b.cast_vec(direction))
    n = b.normalize(b.cast_vec(normal))
    factor = b.mul(b.two, b.dot(d, n))
    return b.normalize(b.vec_sub(d, b.vec_scale(n, factor)))


def refract_vector(
    direction: Vec3Like,
    normal: Vec3Like | tuple[int, int, int],
    n1: Scalar,
    n2: Scalar,
    backend: PrecisionBackend | None = None,
) -> tuple[Vec3Like, bool]:
    """Apply Snell's law in vector form with total internal reflection fallback.

    Returns `(outgoing_unit_direction, is_total_internal_reflection)`.
    """
    b = backend or PrecisionBackend.for_name("float64")
    d = b.normalize(b.cast_vec(direction))
    n = b.normalize(b.cast_vec(normal))
    cos_i = b.sub(b.zero, b.dot(d, n))
    if cos_i < b.zero:
        n = b.vec_scale(n, b.sub(b.zero, b.one))
        cos_i = b.sub(b.zero, cos_i)

    eta = b.div(b.cast(n1), b.cast(n2))
    sin2_t = b.mul(b.mul(eta, eta), b.sub(b.one, b.mul(cos_i, cos_i)))
    k = b.sub(b.one, sin2_t)
    if k < b.zero:
        return reflect_vector(d, n, b), True

    cos_t = b.sqrt(k)
    scale_n = b.sub(b.mul(eta, cos_i), cos_t)
    transmitted = b.vec_add(b.vec_scale(d, eta), b.vec_scale(n, scale_n))
    return b.normalize(transmitted), False
