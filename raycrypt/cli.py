"""Command-line interface for RayCrypt.

Subcommands:
    validate    Validate a scene JSON configuration file.
    trace       Trace a ray deterministically through a scene.
    encode      Encode a dictionary symbol string into exact ray segment(s).
    decode      Decode ray segment JSON (file, stdin '-', or string) or a single ray.
    sensitivity Run empirical angular and/or dimension perturbation sweeps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .codec import EncodedMessage, decode_rays, encode_message, trace_ray
from .schema import (
    SUPPORTED_MODES,
    SUPPORTED_PRECISIONS,
    ValidationError,
    load_scene,
)
from .sensitivity import (
    analyze_angular_sensitivity,
    analyze_dimension_sensitivity,
)


def _fmt_vec(vec: Sequence[object]) -> str:
    parts = [f"{float(v):.6g}" for v in vec]
    return f"[{', '.join(parts)}]"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raycrypt",
        description=(
            "Experimental geometric ray-surface data representation engine "
            "(not a validated cryptosystem)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a RayCrypt scene JSON file.")
    p_val.add_argument("config", help="Path to scene JSON configuration file.")
    p_val.add_argument("--precision", choices=sorted(SUPPORTED_PRECISIONS))
    p_val.add_argument("--json", action="store_true", help="Emit validation summary as JSON.")

    p_trace = sub.add_parser("trace", help="Trace a ray deterministically through a scene.")
    p_trace.add_argument("config", help="Path to scene JSON configuration file.")
    p_trace.add_argument("--origin", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p_trace.add_argument("--direction", nargs=3, type=float, metavar=("DX", "DY", "DZ"))
    p_trace.add_argument("--max-bounces", type=int)
    p_trace.add_argument("--mode", choices=sorted(SUPPORTED_MODES))
    p_trace.add_argument("--precision", choices=sorted(SUPPORTED_PRECISIONS))
    p_trace.add_argument("--ior-outside", type=float)
    p_trace.add_argument("--ior-inside", type=float)
    p_trace.add_argument("--json", action="store_true", help="Emit trace output as JSON.")

    p_enc = sub.add_parser("encode", help="Encode a symbol string into exact ray segment(s).")
    p_enc.add_argument("config", help="Path to scene JSON configuration file.")
    p_enc.add_argument("message", help="String composed of symbols from incident_dictionary.")
    p_enc.add_argument("--precision", choices=sorted(SUPPORTED_PRECISIONS))
    p_enc.add_argument("--output", help="Optional path to write encoded JSON.")
    p_enc.add_argument("--json", action="store_true", help="Emit encoded payload as JSON.")

    p_dec = sub.add_parser("decode", help="Decode encoded rays or a single ray into symbols.")
    p_dec.add_argument("config", help="Path to scene JSON configuration file.")
    p_dec.add_argument(
        "payload",
        nargs="?",
        help="Encoded JSON file path, '-' for stdin, or raw JSON string.",
    )
    p_dec.add_argument("--origin", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p_dec.add_argument("--direction", nargs=3, type=float, metavar=("DX", "DY", "DZ"))
    p_dec.add_argument("--max-bounces", type=int)
    p_dec.add_argument("--mode", choices=sorted(SUPPORTED_MODES))
    p_dec.add_argument("--precision", choices=sorted(SUPPORTED_PRECISIONS))
    p_dec.add_argument("--json", action="store_true", help="Emit decoded result as JSON.")

    p_sens = sub.add_parser(
        "sensitivity",
        help="Run empirical perturbation sensitivity sweeps (not a security proof).",
    )
    p_sens.add_argument("config", help="Path to scene JSON configuration file.")
    p_sens.add_argument("--kind", choices=("angular", "dimension", "both"), default="both")
    p_sens.add_argument("--axis", choices=("width", "height", "depth", "all"), default="width")
    p_sens.add_argument("--deltas", nargs="+", type=float, help="Custom perturbation magnitudes.")
    p_sens.add_argument("--mode", choices=sorted(SUPPORTED_MODES))
    p_sens.add_argument("--max-bounces", type=int)
    p_sens.add_argument("--precision", choices=sorted(SUPPORTED_PRECISIONS))
    p_sens.add_argument("--json", action="store_true", help="Emit report as JSON.")

    return parser


def _cmd_validate(args: argparse.Namespace) -> int:
    scene = load_scene(args.config, precision_override=args.precision)
    summary = {
        "valid": True,
        "config": str(args.config),
        "project": scene.metadata.project,
        "shape": scene.geometry.shape,
        "dimensions": {
            "width": float(scene.geometry.width),
            "height": float(scene.geometry.height),
            "depth": float(scene.geometry.depth),
        },
        "faces": len(scene.faces),
        "precision": scene.laser_settings.precision,
        "interaction_mode": scene.laser_settings.interaction_mode,
        "max_bounces": scene.laser_settings.max_bounces,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"VALID: {args.config} "
            f"(shape={summary['shape']}, faces={summary['faces']}, "
            f"precision={summary['precision']}, mode={summary['interaction_mode']}, "
            f"max_bounces={summary['max_bounces']})"
        )
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    scene = load_scene(args.config, precision_override=args.precision)
    result = trace_ray(
        scene,
        origin=tuple(args.origin) if args.origin else None,
        direction=tuple(args.direction) if args.direction else None,
        max_bounces=args.max_bounces,
        interaction_mode=args.mode,
        precision=args.precision,
        ior_outside=args.ior_outside,
        ior_inside=args.ior_inside,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(
        f"RayCrypt Trace | mode={result.interaction_mode} | "
        f"precision={result.precision} | bounces={len(result.bounces)} | "
        f"stopped={result.stopped_reason}"
    )
    print(f"Symbols: {result.symbols!r}")
    for bounce in result.bounces:
        flags = []
        if bounce.corner_or_edge:
            flags.append("corner/edge")
        if bounce.grazing:
            flags.append("grazing")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(
            f"  #{bounce.index:<2d} face={bounce.face_id:<6s} side={bounce.side:<7s} "
            f"sym={bounce.symbol} event={bounce.event:<7s} "
            f"t={float(bounce.distance):.6g} pt={_fmt_vec(bounce.point)}{flag_str}"
        )
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    scene = load_scene(args.config, precision_override=args.precision)
    encoded = encode_message(args.message, scene, precision=args.precision)
    payload_text = json.dumps(encoded.to_dict(), indent=2)
    if args.output:
        Path(args.output).write_text(payload_text + "\n", encoding="utf-8")
    if args.json or not args.output:
        print(payload_text)
    else:
        print(
            f"Encoded {len(encoded.message)} symbol(s) into {len(encoded.rays)} ray(s) "
            f"-> {args.output}"
        )
    return 0


def _load_encoded_payload(raw_arg: str) -> EncodedMessage:
    if raw_arg == "-":
        text = sys.stdin.read()
    else:
        candidate = Path(raw_arg)
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8")
        else:
            text = raw_arg
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid encoded JSON payload: {exc}") from exc
    return EncodedMessage.from_dict(parsed)


def _cmd_decode(args: argparse.Namespace) -> int:
    scene = load_scene(args.config, precision_override=args.precision)
    if args.payload is not None:
        encoded = _load_encoded_payload(args.payload)
        decoded = decode_rays(encoded.rays, scene, precision=args.precision or encoded.precision)
        ray_count = len(encoded.rays)
    else:
        result = trace_ray(
            scene,
            origin=tuple(args.origin) if args.origin else None,
            direction=tuple(args.direction) if args.direction else None,
            max_bounces=args.max_bounces,
            interaction_mode=args.mode,
            precision=args.precision,
        )
        decoded = result.symbols
        ray_count = 1

    if args.json:
        print(json.dumps({"decoded": decoded, "ray_count": ray_count}, indent=2))
    else:
        print(decoded)
    return 0


def _print_sensitivity_report(report: object) -> None:
    from .sensitivity import SensitivityReport

    assert isinstance(report, SensitivityReport)
    print(
        f"Sensitivity Report | kind={report.kind} | param={report.parameter} | "
        f"mode={report.interaction_mode} | precision={report.precision}"
    )
    print(
        f"Baseline: symbols={report.baseline_symbols!r} "
        f"(bounces={report.baseline_bounce_count})"
    )
    print(
        f"Summary: first_div_delta={report.first_nonzero_divergence_delta} | "
        f"mean_div_ratio={report.mean_divergence_ratio:.4f} | "
        f"max_endpoint_dist={report.max_endpoint_distance}"
    )
    for t in report.trials:
        ep = f"{t.endpoint_distance:.6g}" if t.endpoint_distance is not None else "n/a"
        print(
            f"  delta={t.delta:<10g} sym={t.symbols!r:<12s} "
            f"hamming={t.hamming_distance} div={t.divergence_ratio:.3f} "
            f"first={str(t.first_divergence_bounce):<4s} ep_dist={ep}"
        )
    print(f"Note: {report.disclaimer}")


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    scene = load_scene(args.config, precision_override=args.precision)
    reports = []
    if args.kind in ("angular", "both"):
        reports.append(
            analyze_angular_sensitivity(
                scene,
                deltas=args.deltas,
                interaction_mode=args.mode,
                max_bounces=args.max_bounces,
                precision=args.precision,
            )
        )
    if args.kind in ("dimension", "both"):
        reports.append(
            analyze_dimension_sensitivity(
                scene,
                deltas=args.deltas,
                axis=args.axis,
                interaction_mode=args.mode,
                max_bounces=args.max_bounces,
                precision=args.precision,
            )
        )
    if args.json:
        payload = (
            reports[0].to_dict()
            if len(reports) == 1
            else {"reports": [r.to_dict() for r in reports]}
        )
        print(json.dumps(payload, indent=2))
    else:
        for idx, report in enumerate(reports):
            if idx > 0:
                print()
            _print_sensitivity_report(report)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "trace":
            return _cmd_trace(args)
        if args.command == "encode":
            return _cmd_encode(args)
        if args.command == "decode":
            return _cmd_decode(args)
        if args.command == "sensitivity":
            return _cmd_sensitivity(args)
        parser.error(f"Unknown command: {args.command}")
    except (ValidationError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
