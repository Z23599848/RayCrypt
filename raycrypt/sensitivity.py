"""Empirical perturbation sensitivity analysis for RayCrypt scenes.

Measures how ray bounce sequences, endpoints, and exit directions change under
small angular perturbations (`delta_theta`) and scene-dimension perturbations.

IMPORTANT: Sensitivity to input perturbation is an empirical numerical metric.
It does NOT establish cryptographic security, diffusion, or collision resistance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .codec import TraceResult, trace_ray
from .geometry import PrecisionBackend
from .schema import (
    GeometryConfig,
    Scalar,
    SceneConfig,
    ValidationError,
    Vec3Like,
)

DEFAULT_ANGULAR_DELTAS: tuple[float, ...] = (
    0.0,
    1e-12,
    1e-9,
    1e-6,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
)

DEFAULT_DIMENSION_DELTAS: tuple[float, ...] = (
    0.0,
    1e-9,
    1e-6,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
)

SENSITIVITY_DISCLAIMER = (
    "These metrics measure empirical geometric/numerical sensitivity only. "
    "They do not validate cryptographic security, irreversibility, or hashing quality."
)


@dataclass(frozen=True)
class PerturbationTrial:
    """Comparison of a single perturbed trace against the baseline trace."""

    delta: float
    symbols: str
    hamming_distance: int
    divergence_ratio: float
    first_divergence_bounce: int | None
    endpoint_distance: float | None
    exit_angle_rad: float | None
    bounce_count: int
    stopped_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "symbols": self.symbols,
            "hamming_distance": self.hamming_distance,
            "divergence_ratio": round(self.divergence_ratio, 6),
            "first_divergence_bounce": self.first_divergence_bounce,
            "endpoint_distance": (
                round(self.endpoint_distance, 12)
                if self.endpoint_distance is not None
                else None
            ),
            "exit_angle_rad": (
                round(self.exit_angle_rad, 12)
                if self.exit_angle_rad is not None
                else None
            ),
            "bounce_count": self.bounce_count,
            "stopped_reason": self.stopped_reason,
        }


@dataclass(frozen=True)
class SensitivityReport:
    """Structured summary of an empirical perturbation sweep."""

    kind: str
    parameter: str
    precision: str
    interaction_mode: str
    baseline_symbols: str
    baseline_bounce_count: int
    trials: tuple[PerturbationTrial, ...]
    first_nonzero_divergence_delta: float | None
    mean_divergence_ratio: float
    max_endpoint_distance: float | None
    disclaimer: str = SENSITIVITY_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "parameter": self.parameter,
            "precision": self.precision,
            "interaction_mode": self.interaction_mode,
            "baseline_symbols": self.baseline_symbols,
            "baseline_bounce_count": self.baseline_bounce_count,
            "first_nonzero_divergence_delta": self.first_nonzero_divergence_delta,
            "mean_divergence_ratio": round(self.mean_divergence_ratio, 6),
            "max_endpoint_distance": (
                round(self.max_endpoint_distance, 12)
                if self.max_endpoint_distance is not None
                else None
            ),
            "trials": [t.to_dict() for t in self.trials],
            "disclaimer": self.disclaimer,
        }


def _rotate_direction(
    direction: Vec3Like,
    delta_theta: Scalar,
    backend: PrecisionBackend,
) -> Vec3Like:
    """Rotate `direction` by `delta_theta` radians around a deterministic orthogonal axis."""
    d = backend.normalize(backend.cast_vec(direction))
    # Pick a fixed reference vector not parallel to d.
    if backend.abs(d[0]) < backend.cast("0.9"):
        ref = (backend.one, backend.zero, backend.zero)
    else:
        ref = (backend.zero, backend.one, backend.zero)
    # Build orthonormal vector u perpendicular to d.
    axis = backend.normalize(backend.cross(d, ref))
    perp = backend.cross(axis, d)
    cos_t, sin_t = backend.cos_sin(delta_theta)
    rotated = backend.vec_add(backend.vec_scale(d, cos_t), backend.vec_scale(perp, sin_t))
    return backend.normalize(rotated)


def _compare_traces(
    delta: float,
    baseline: TraceResult,
    perturbed: TraceResult,
    backend: PrecisionBackend,
) -> PerturbationTrial:
    base_sym = baseline.symbols
    pert_sym = perturbed.symbols
    max_len = max(len(base_sym), len(pert_sym))

    hamming = 0
    first_div: int | None = None
    for idx in range(max_len):
        bc = base_sym[idx] if idx < len(base_sym) else None
        pc = pert_sym[idx] if idx < len(pert_sym) else None
        if bc != pc:
            hamming += 1
            if first_div is None:
                first_div = idx + 1

    div_ratio = (hamming / max_len) if max_len > 0 else 0.0

    if baseline.bounces and perturbed.bounces:
        endpoint_dist: float | None = backend.distance(
            baseline.bounces[-1].point,
            perturbed.bounces[-1].point,
        )
        dot_exit = backend.dot(
            backend.normalize(baseline.final_direction),
            backend.normalize(perturbed.final_direction),
        )
        exit_angle: float | None = backend.acos(dot_exit)
    else:
        endpoint_dist = None
        exit_angle = None

    return PerturbationTrial(
        delta=delta,
        symbols=pert_sym,
        hamming_distance=hamming,
        divergence_ratio=div_ratio,
        first_divergence_bounce=first_div,
        endpoint_distance=endpoint_dist,
        exit_angle_rad=exit_angle,
        bounce_count=len(perturbed.bounces),
        stopped_reason=perturbed.stopped_reason,
    )


def _build_report(
    kind: str,
    parameter: str,
    precision: str,
    mode: str,
    baseline: TraceResult,
    trials: list[PerturbationTrial],
) -> SensitivityReport:
    first_div_delta: float | None = None
    for trial in trials:
        if trial.delta != 0.0 and trial.hamming_distance > 0:
            first_div_delta = trial.delta
            break

    nonzero_trials = [t for t in trials if t.delta != 0.0]
    pool = nonzero_trials if nonzero_trials else trials
    mean_div = sum(t.divergence_ratio for t in pool) / len(pool) if pool else 0.0
    dists = [t.endpoint_distance for t in pool if t.endpoint_distance is not None]
    max_dist = max(dists) if dists else None

    return SensitivityReport(
        kind=kind,
        parameter=parameter,
        precision=precision,
        interaction_mode=mode,
        baseline_symbols=baseline.symbols,
        baseline_bounce_count=len(baseline.bounces),
        trials=tuple(trials),
        first_nonzero_divergence_delta=first_div_delta,
        mean_divergence_ratio=mean_div,
        max_endpoint_distance=max_dist,
    )


def analyze_angular_sensitivity(
    scene: SceneConfig,
    *,
    deltas: Sequence[float | Scalar] | None = None,
    interaction_mode: str | None = None,
    max_bounces: int | None = None,
    precision: str | None = None,
) -> SensitivityReport:
    """Measure bounce-sequence and endpoint divergence vs angular perturbation `delta_theta`."""
    prec = precision or scene.laser_settings.precision
    mode = interaction_mode or scene.laser_settings.interaction_mode
    backend = PrecisionBackend.for_name(prec)
    delta_list = list(deltas) if deltas is not None else list(DEFAULT_ANGULAR_DELTAS)

    baseline = trace_ray(
        scene,
        interaction_mode=mode,
        max_bounces=max_bounces,
        precision=prec,
    )
    trials: list[PerturbationTrial] = []
    for raw_delta in delta_list:
        d_scalar = backend.cast(raw_delta)
        perturbed_dir = (
            scene.laser_settings.direction
            if d_scalar == backend.zero
            else _rotate_direction(scene.laser_settings.direction, d_scalar, backend)
        )
        perturbed = trace_ray(
            scene,
            direction=perturbed_dir,
            interaction_mode=mode,
            max_bounces=max_bounces,
            precision=prec,
        )
        trials.append(_compare_traces(float(raw_delta), baseline, perturbed, backend))

    return _build_report("angular", "delta_theta_rad", prec, mode, baseline, trials)


def analyze_dimension_sensitivity(
    scene: SceneConfig,
    *,
    deltas: Sequence[float | Scalar] | None = None,
    axis: str = "width",
    interaction_mode: str | None = None,
    max_bounces: int | None = None,
    precision: str | None = None,
) -> SensitivityReport:
    """Measure bounce-sequence and endpoint divergence vs box-dimension perturbation."""
    if axis not in {"width", "height", "depth", "all"}:
        raise ValidationError(
            f"unsupported dimension axis {axis!r}; expected one of ['all', 'depth', 'height', 'width']"
        )
    prec = precision or scene.laser_settings.precision
    mode = interaction_mode or scene.laser_settings.interaction_mode
    backend = PrecisionBackend.for_name(prec)
    delta_list = list(deltas) if deltas is not None else list(DEFAULT_DIMENSION_DELTAS)

    baseline = trace_ray(
        scene,
        interaction_mode=mode,
        max_bounces=max_bounces,
        precision=prec,
    )
    trials: list[PerturbationTrial] = []
    for raw_delta in delta_list:
        d_scalar = backend.cast(raw_delta)
        width = backend.cast(scene.geometry.width)
        height = backend.cast(scene.geometry.height)
        depth = backend.cast(scene.geometry.depth)
        if axis in ("width", "all"):
            width = backend.add(width, d_scalar)
        if axis in ("height", "all"):
            height = backend.add(height, d_scalar)
        if axis in ("depth", "all"):
            depth = backend.add(depth, d_scalar)
        if width <= backend.zero or height <= backend.zero or depth <= backend.zero:
            raise ValidationError(f"perturbation {raw_delta} produces non-positive box dimension")

        perturbed_scene = SceneConfig(
            metadata=scene.metadata,
            geometry=GeometryConfig(
                shape=scene.geometry.shape,
                width=width,
                height=height,
                depth=depth,
                center=scene.geometry.center,
            ),
            laser_settings=scene.laser_settings,
            faces=scene.faces,
        )
        perturbed = trace_ray(
            perturbed_scene,
            interaction_mode=mode,
            max_bounces=max_bounces,
            precision=prec,
        )
        trials.append(_compare_traces(float(raw_delta), baseline, perturbed, backend))

    return _build_report("dimension", axis, prec, mode, baseline, trials)
