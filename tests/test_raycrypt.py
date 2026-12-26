"""Comprehensive unit, physics, round-trip codec, sensitivity, and CLI tests."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from raycrypt import (
    AxisAlignedBox,
    EncodedMessage,
    Plane,
    ValidationError,
    analyze_angular_sensitivity,
    analyze_dimension_sensitivity,
    decode_rays,
    encode_message,
    intersect_ray_box,
    intersect_ray_plane,
    load_scene,
    reflect_vector,
    refract_vector,
    trace_ray,
    validate_scene,
)
from raycrypt.geometry import PrecisionBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schema.json"


def _raw_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


class TestSchemaValidation(unittest.TestCase):
    def test_default_schema_json_validates_float64(self) -> None:
        scene = load_scene(SCHEMA_PATH)
        self.assertEqual(scene.geometry.shape, "cube")
        self.assertEqual(len(scene.faces), 6)
        self.assertEqual(scene.laser_settings.precision, "float64")
        self.assertEqual(scene.laser_settings.max_bounces, 8)
        self.assertEqual(scene.laser_settings.interaction_mode, "reflect")

    def test_default_schema_json_validates_decimal128(self) -> None:
        scene = load_scene(SCHEMA_PATH, precision_override="decimal128")
        self.assertEqual(scene.laser_settings.precision, "decimal128")
        self.assertIsInstance(scene.geometry.width, Decimal)
        self.assertIsInstance(scene.laser_settings.direction[0], Decimal)

    def test_missing_section_raises(self) -> None:
        data = _raw_schema()
        del data["geometry"]
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_zero_direction_rejected(self) -> None:
        data = _raw_schema()
        data["laser_settings"]["direction"] = [0, 0, 0]
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_non_positive_dimension_rejected(self) -> None:
        data = _raw_schema()
        data["geometry"]["dimensions"]["width"] = 0
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_bool_max_bounces_rejected(self) -> None:
        data = _raw_schema()
        data["laser_settings"]["max_bounces"] = True
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_unsupported_precision_rejected(self) -> None:
        data = _raw_schema()
        data["laser_settings"]["precision"] = "float16"
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_unsupported_interaction_mode_rejected(self) -> None:
        data = _raw_schema()
        data["laser_settings"]["interaction_mode"] = "diffract"
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_ior_below_one_rejected(self) -> None:
        data = _raw_schema()
        data["laser_settings"]["ior_inside"] = 0.5
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_duplicate_symbol_rejected(self) -> None:
        data = _raw_schema()
        data["incident_dictionary"]["faces"][1]["outside_value"] = "a"
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_non_axis_aligned_normal_rejected(self) -> None:
        data = _raw_schema()
        data["incident_dictionary"]["faces"][0]["normal"] = [1, 1, 0]
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_wrong_face_count_rejected(self) -> None:
        data = _raw_schema()
        data["incident_dictionary"]["faces"].pop()
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_unsupported_shape_rejected(self) -> None:
        data = _raw_schema()
        data["geometry"]["shape"] = "sphere"
        with self.assertRaises(ValidationError):
            validate_scene(data)

    def test_invalid_json_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_scene(bad)


class TestGeometryPhysics(unittest.TestCase):
    def setUp(self) -> None:
        self.box = AxisAlignedBox(center=(0.0, 0.0, 0.0), width=10.0, height=10.0, depth=10.0)
        self.b = PrecisionBackend.for_name("float64")

    def test_ray_plane_hit_and_parallel_miss(self) -> None:
        plane = Plane(point=(0.0, 5.0, 0.0), normal=(0.0, 1.0, 0.0), face_id="top")
        hit = intersect_ray_plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), plane, self.b)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertAlmostEqual(float(hit.t), 5.0, places=9)
        self.assertEqual(hit.side, "inside")
        self.assertEqual(hit.face_id, "top")

        miss = intersect_ray_plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), plane, self.b)
        self.assertIsNone(miss)

    def test_ray_box_outside_hit_and_miss(self) -> None:
        hit = intersect_ray_box((0.0, -15.0, 0.0), (0.0, 1.0, 0.0), self.box, self.b)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.side, "outside")
        self.assertEqual(hit.outward_normal, (0, -1, 0))
        self.assertAlmostEqual(float(hit.t), 10.0, places=9)
        self.assertEqual(hit.point, (0.0, -5.0, 0.0))

        miss = intersect_ray_box((0.0, -15.0, 0.0), (1.0, 0.0, 0.0), self.box, self.b)
        self.assertIsNone(miss)

    def test_ray_box_inside_hit(self) -> None:
        hit = intersect_ray_box((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.box, self.b)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.side, "inside")
        self.assertEqual(hit.outward_normal, (0, 0, 1))
        self.assertAlmostEqual(float(hit.point[2]), 5.0, places=9)

    def test_corner_and_edge_detection(self) -> None:
        edge_hit = intersect_ray_box((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), self.box, self.b)
        self.assertIsNotNone(edge_hit)
        assert edge_hit is not None
        self.assertTrue(edge_hit.corner_or_edge)
        self.assertEqual(len(edge_hit.tied_normals), 2)

        corner_hit = intersect_ray_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), self.box, self.b)
        self.assertIsNotNone(corner_hit)
        assert corner_hit is not None
        self.assertTrue(corner_hit.corner_or_edge)
        self.assertEqual(len(corner_hit.tied_normals), 3)

    def test_grazing_parallel_on_face(self) -> None:
        # Travelling inside on the boundary y = +5 toward +x.
        hit = intersect_ray_box((-4.0, 5.0, 0.0), (1.0, 0.0, 0.0), self.box, self.b)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit.grazing)
        self.assertEqual(hit.outward_normal, (1, 0, 0))

    def test_specular_reflection_laws(self) -> None:
        d = self.b.normalize((0.6, -0.8, 0.0))
        n = (0, 1, 0)
        r = reflect_vector(d, n, self.b)
        self.assertAlmostEqual(float(self.b.vec_norm(r)), 1.0, places=12)
        self.assertAlmostEqual(float(r[0]), float(d[0]), places=12)
        self.assertAlmostEqual(float(r[1]), -float(d[1]), places=12)
        self.assertAlmostEqual(float(r[2]), 0.0, places=12)

    def test_snells_law_and_total_internal_reflection(self) -> None:
        # Air -> Glass at 30 degrees incidence.
        theta1 = math.radians(30.0)
        d = (math.sin(theta1), -math.cos(theta1), 0.0)
        n = (0, 1, 0)
        t_vec, is_tir = refract_vector(d, n, 1.0, 1.5, self.b)
        self.assertFalse(is_tir)
        sin_t = abs(float(t_vec[0]))
        self.assertAlmostEqual(1.0 * math.sin(theta1), 1.5 * sin_t, places=12)

        # Glass -> Air beyond critical angle arcsin(1/1.5) ≈ 41.81 deg -> TIR.
        theta_crit_exceed = math.radians(60.0)
        d_tir = (math.sin(theta_crit_exceed), math.cos(theta_crit_exceed), 0.0)
        out_dir, is_tir = refract_vector(d_tir, n, 1.5, 1.0, self.b)
        self.assertTrue(is_tir)
        # Must match specular reflection.
        refl = reflect_vector(d_tir, n, self.b)
        for a, b_val in zip(out_dir, refl):
            self.assertAlmostEqual(float(a), float(b_val), places=12)

    def test_decimal128_high_precision_reflection_norm(self) -> None:
        b = PrecisionBackend.for_name("decimal128")
        d = (Decimal("0.1"), Decimal("1.0"), Decimal("0.2"))
        r = reflect_vector(d, (0, 1, 0), b)
        norm = b.vec_norm(r)
        self.assertLess(abs(norm - Decimal(1)), Decimal("1e-30"))


class TestTracerAndCodec(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = load_scene(SCHEMA_PATH)

    def test_trace_default_schema_reflect(self) -> None:
        res = trace_ray(self.scene)
        self.assertEqual(res.symbols, "2")
        self.assertEqual(res.bounces[0].face_id, "bottom")
        self.assertEqual(res.bounces[0].side, "outside")
        self.assertEqual(res.bounces[0].event, "reflect")
        self.assertTrue(res.escaped)
        self.assertEqual(res.stopped_reason, "escaped")

    def test_trace_default_schema_refract(self) -> None:
        res = trace_ray(self.scene, interaction_mode="refract", ior_outside=1.0, ior_inside=1.5)
        self.assertEqual(res.symbols, "2a")
        self.assertEqual([b.event for b in res.bounces], ["refract", "refract"])
        self.assertEqual([b.side for b in res.bounces], ["outside", "inside"])
        self.assertTrue(res.escaped)

    def test_trace_default_schema_enter_and_reflect(self) -> None:
        res = trace_ray(self.scene, interaction_mode="enter_and_reflect", max_bounces=8)
        self.assertEqual(len(res.bounces), 8)
        self.assertEqual(res.bounces[0].side, "outside")
        self.assertEqual(res.bounces[0].event, "enter")
        self.assertEqual(res.bounces[0].symbol, "2")
        for bounce in res.bounces[1:]:
            self.assertEqual(bounce.side, "inside")
            self.assertEqual(bounce.event, "reflect")
            self.assertIn(bounce.symbol, "abcdef")

    def test_trace_refract_internal_tir_bounces(self) -> None:
        # Near top wall with shallow grazing angle (71.6 deg > 41.8 deg critical) -> TIR.
        res = trace_ray(
            self.scene,
            origin=(0.0, 4.5, 0.0),
            direction=(0.9, 0.3, 0.0),
            interaction_mode="refract",
            ior_outside=1.0,
            ior_inside=1.5,
            max_bounces=4,
        )
        events = [b.event for b in res.bounces]
        self.assertIn("tir", events)

    def test_trace_determinism(self) -> None:
        r1 = trace_ray(self.scene, interaction_mode="enter_and_reflect", max_bounces=8)
        r2 = trace_ray(self.scene, interaction_mode="enter_and_reflect", max_bounces=8)
        self.assertEqual(r1.symbols, r2.symbols)
        self.assertEqual(r1.to_dict(), r2.to_dict())

    def test_encode_decode_single_symbols_all_12(self) -> None:
        for sym in "abcdef123456":
            enc = encode_message(sym, self.scene)
            self.assertTrue(enc.single_ray, f"Expected 1 ray for {sym!r}")
            self.assertEqual(decode_rays(enc.rays, self.scene), sym)

    def test_encode_decode_single_ray_multi_bounce(self) -> None:
        for msg in ("ab", "ac", "ace", "acebdf", "abcf", "ecfa"):
            enc = encode_message(msg, self.scene)
            self.assertTrue(enc.single_ray, f"Expected single ray for {msg!r}, got {len(enc.rays)}")
            self.assertEqual(decode_rays(enc.rays, self.scene), msg)

    def test_encode_decode_arbitrary_messages_segmented(self) -> None:
        cases = (
            "",
            "aa",
            "aaa",
            "aca",
            "abcdef",
            "123456",
            "a1b2c3d4e5f6",
            "fedcbaabbccdd123321acebdf",
        )
        for msg in cases:
            enc = encode_message(msg, self.scene)
            decoded = decode_rays(enc.rays, self.scene)
            self.assertEqual(decoded, msg)
            # Verify serialization round-trip as well.
            restored = EncodedMessage.from_dict(enc.to_dict())
            self.assertEqual(decode_rays(restored.rays, self.scene), msg)

    def test_encode_decode_decimal128_round_trip(self) -> None:
        dec_scene = load_scene(SCHEMA_PATH, precision_override="decimal128")
        msg = "acebdf123aa"
        enc = encode_message(msg, dec_scene, precision="decimal128")
        self.assertEqual(enc.precision, "decimal128")
        self.assertEqual(decode_rays(enc.rays, dec_scene, precision="decimal128"), msg)

    def test_encode_unknown_symbol_raises(self) -> None:
        with self.assertRaises(ValidationError):
            encode_message("abcZ", self.scene)


class TestSensitivity(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = load_scene(SCHEMA_PATH)

    def test_angular_sensitivity_zero_and_nonzero(self) -> None:
        report = analyze_angular_sensitivity(
            self.scene,
            deltas=[0.0, 1e-6, 1e-2, 0.1],
            interaction_mode="enter_and_reflect",
            max_bounces=12,
        )
        self.assertEqual(report.kind, "angular")
        self.assertEqual(report.trials[0].hamming_distance, 0)
        self.assertIsNone(report.trials[0].first_divergence_bounce)
        self.assertIn("not validate cryptographic security", report.disclaimer)
        for trial in report.trials:
            self.assertGreaterEqual(trial.divergence_ratio, 0.0)
            self.assertLessEqual(trial.divergence_ratio, 1.0)
        # 0.1 rad angular perturbation must divert bounce path and endpoint substantially.
        self.assertGreater(report.trials[-1].endpoint_distance or 0.0, 0.1)

    def test_dimension_sensitivity_report(self) -> None:
        report = analyze_dimension_sensitivity(
            self.scene,
            deltas=[0.0, 1e-4, 0.5, 2.0],
            axis="all",
            interaction_mode="enter_and_reflect",
            max_bounces=10,
        )
        self.assertEqual(report.kind, "dimension")
        self.assertEqual(report.parameter, "all")
        self.assertEqual(report.trials[0].hamming_distance, 0)
        self.assertIsNotNone(report.max_endpoint_distance)
        self.assertGreater(report.max_endpoint_distance or 0.0, 0.1)

    def test_decimal128_resolves_sub_float64_perturbation(self) -> None:
        # 1e-18 rad is below float64 machine epsilon (~2.2e-16) relative to 1.0.
        data = copy.deepcopy(_raw_schema())
        data["laser_settings"]["origin"] = [0, 0, 0]
        data["laser_settings"]["direction"] = [0.2, 0.9, 0.3]
        data["laser_settings"]["max_bounces"] = 4

        scene_f64 = validate_scene(data, precision_override="float64")
        scene_d128 = validate_scene(data, precision_override="decimal128")

        rep_f64 = analyze_angular_sensitivity(scene_f64, deltas=[1e-18])
        rep_d128 = analyze_angular_sensitivity(scene_d128, deltas=[Decimal("1e-18")])

        # float64 collapses the exit angle to 0 while decimal128 preserves it.
        self.assertEqual(rep_f64.trials[0].endpoint_distance, 0.0)
        self.assertGreater(rep_d128.trials[0].endpoint_distance or 0.0, 0.0)


class TestCLI(unittest.TestCase):
    def _run(self, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "raycrypt", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            input=input_text,
            check=False,
        )

    def test_cli_validate(self) -> None:
        proc = self._run("validate", "schema.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VALID:", proc.stdout)

    def test_cli_trace_default_and_json(self) -> None:
        proc = self._run("trace", "schema.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Symbols: '2'", proc.stdout)

        proc_json = self._run("trace", "schema.json", "--mode", "enter_and_reflect", "--json")
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        parsed = json.loads(proc_json.stdout)
        self.assertEqual(parsed["bounce_count"], 8)

    def test_cli_encode_decode_round_trip(self) -> None:
        enc_proc = self._run("encode", "schema.json", "acebdf12a")
        self.assertEqual(enc_proc.returncode, 0, enc_proc.stderr)
        dec_proc = self._run("decode", "schema.json", "-", input_text=enc_proc.stdout)
        self.assertEqual(dec_proc.returncode, 0, dec_proc.stderr)
        self.assertEqual(dec_proc.stdout.strip(), "acebdf12a")

    def test_cli_decode_single_ray(self) -> None:
        proc = self._run("decode", "schema.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "2")

    def test_cli_sensitivity(self) -> None:
        proc = self._run(
            "sensitivity",
            "schema.json",
            "--mode",
            "enter_and_reflect",
            "--json",
            "--deltas",
            "0",
            "0.01",
            "0.1",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(len(parsed["reports"]), 2)

    def test_cli_invalid_config_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad.json"
            data = _raw_schema()
            data["laser_settings"]["direction"] = [0, 0, 0]
            bad.write_text(json.dumps(data), encoding="utf-8")
            proc = self._run("validate", str(bad))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("direction", proc.stderr)


if __name__ == "__main__":
    unittest.main()
