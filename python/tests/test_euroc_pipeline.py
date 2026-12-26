"""Tests for EuRoC MAV zero-dep PNG decoder, F03 motion hysteresis, per-modality
ranges, and full C++ euroc_eval -> JSON -> Python -> Markdown L3 integration.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.qa_pipeline import (  # noqa: E402
    PipelineConfig,
    audit_euroc_camera_frames,
    decode_gray8_png_bytes,
    run_episode_pipeline,
    run_euroc_evaluation,
    velocities_to_motion_states,
)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _encode_gray8_png(
    pixels: List[List[int]],
    *,
    filter_type: int = 0,
    split_idat: bool = False,
    bit_depth: int = 8,
    color_type: int = 0,
    interlace: int = 0,
) -> bytes:
    h = len(pixels)
    w = len(pixels[0])
    raw = bytearray()
    prev_row = [0] * w
    for r in range(h):
        row = pixels[r]
        raw.append(filter_type)
        for c in range(w):
            x = row[c]
            a = row[c - 1] if c > 0 else 0
            b = prev_row[c]
            c_ul = prev_row[c - 1] if c > 0 else 0
            if filter_type == 0:
                f = x
            elif filter_type == 1:
                f = (x - a) & 0xFF
            elif filter_type == 2:
                f = (x - b) & 0xFF
            elif filter_type == 3:
                f = (x - ((a + b) // 2)) & 0xFF
            elif filter_type == 4:
                p = a + b - c_ul
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c_ul)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c_ul)
                f = (x - pr) & 0xFF
            else:
                f = x
            raw.append(f)
        prev_row = row

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace)
    comp = zlib.compress(bytes(raw))
    if split_idat and len(comp) > 4:
        mid = len(comp) // 2
        idat = _png_chunk(b"IDAT", comp[:mid]) + _png_chunk(b"IDAT", comp[mid:])
    else:
        idat = _png_chunk(b"IDAT", comp)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + idat + _png_chunk(b"IEND", b"")


def _locate_euroc_eval() -> Optional[Path]:
    env_path = os.environ.get("ROBO_EUROC_EVAL")
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    for candidate in (
        REPO_ROOT / "build-tests" / "euroc_eval",
        REPO_ROOT / "build-ci" / "euroc_eval",
        REPO_ROOT / "build" / "euroc_eval",
    ):
        if candidate.is_file():
            return candidate
    return None


class TestEurocPngDecoder(unittest.TestCase):
    def test_all_five_png_filters_and_multi_idat(self):
        pixels = [
            [10, 50, 200, 255, 0],
            [120, 121, 122, 123, 124],
            [255, 0, 255, 0, 128],
            [33, 77, 111, 189, 240],
        ]
        for filt in range(5):
            raw_bytes = _encode_gray8_png(pixels, filter_type=filt, split_idat=(filt == 4))
            decoded = decode_gray8_png_bytes(raw_bytes)
            self.assertEqual(decoded.width, 5)
            self.assertEqual(decoded.height, 4)
            self.assertEqual(decoded.pixels, pixels, f"mismatch for PNG filter {filt}")

    def test_png_rejects_corrupt_unsupported_and_oversized(self):
        pixels = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
        good = _encode_gray8_png(pixels, filter_type=0)

        # 1. Corrupt CRC
        bad_crc = bytearray(good)
        bad_crc[29] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_gray8_png_bytes(bytes(bad_crc))

        # 2. Truncated file
        with self.assertRaises(ValueError):
            decode_gray8_png_bytes(good[:-5])

        # 3. Unsupported bit depth / color type / interlace / scanline filter
        for kwargs in (
            {"bit_depth": 16},
            {"color_type": 2},
            {"interlace": 1},
            {"filter_type": 5},
        ):
            with self.assertRaises(ValueError):
                decode_gray8_png_bytes(_encode_gray8_png(pixels, **kwargs))  # type: ignore[arg-type]

        # 4. Dimension / pixel safety limit
        with self.assertRaises(ValueError):
            decode_gray8_png_bytes(good, max_width=2)
        with self.assertRaises(ValueError):
            decode_gray8_png_bytes(good, max_pixels=4)

        # 5. Zip-bomb / decompressed size mismatch guard
        ihdr = struct.pack(">IIBBBBB", 3, 3, 8, 0, 0, 0, 0)
        oversized_raw = zlib.compress(b"\x00" * 100)
        bomb = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", oversized_raw) + _png_chunk(b"IEND", b"")
        with self.assertRaises(ValueError):
            decode_gray8_png_bytes(bomb)


class TestEurocMotionAndRanges(unittest.TestCase):
    def test_velocity_hysteresis_filters_chatter_and_dips(self):
        # 2 brief noise frames >= 0.15 ignored; sustained motion >= 3 frames triggers START/RUNNING;
        # brief 2-frame dip <= 0.08 absorbed; 3-frame idle closes END and returns to IDLE.
        vels = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0], [0.2, 0.0, 0.0],  # 2-frame noise (< min_motion_frames=3) -> stay IDLE
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0],  # confirmed motion start at idx 4
            [0.05, 0.0, 0.0], [0.05, 0.0, 0.0],                 # 2-frame dip (< min_idle_frames=3) -> stay RUNNING
            [0.12, 0.0, 0.0],                                   # hysteresis zone (0.08 < 0.12 < 0.15) -> stay RUNNING
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], None,             # 3 idle/None frames -> close at idx 9
        ]
        states = velocities_to_motion_states(
            vels,
            motion_start_speed_mps=0.15,
            motion_stop_speed_mps=0.08,
            min_motion_frames=3,
            min_idle_frames=3,
        )
        self.assertEqual(
            states,
            [
                "IDLE", "IDLE", "IDLE", "IDLE",
                "START", "RUNNING", "RUNNING", "RUNNING", "RUNNING", "END",
                "IDLE", "IDLE", "IDLE",
            ],
        )

    def test_per_modality_physical_ranges(self):
        payload = {
            "schema_version": 1,
            "scenario": "MOD_RANGES",
            "seed": 0,
            "target_timestamps_ns": [0, 50_000_000, 100_000_000],
            "modalities": {
                "imu_wx": {"quality": ["RAW", "RAW", "RAW"], "values": [0.1, 25.0, 0.1]},  # 25 > 20 gyro limit
                "imu_az": {"quality": ["RAW", "RAW", "RAW"], "values": [9.81, 30.0, 9.81]},  # 30 within 200 accel limit
            },
            "episode_states": ["START", "RUNNING", "END"],
            "qa": {
                "total_samples": 3, "is_monotonic": True, "backward_jumps": 0, "duplicates": 0,
                "actual_freq_hz": 20.0, "jitter_std_ms": 0.0, "estimated_dropped_frames": 0, "drop_gap_count": 0,
            },
            "calibration": {"applied": False, "slope": 1.0, "drift_ppm": 0.0, "rmse_ms": 0.0},
            "sync": {"matched_count": 3, "match_rate": 1.0, "p99_error_ms": 0.0, "max_error_ms": 0.0, "multi_stream_groups": 3},
        }
        rep = run_episode_pipeline(
            payload,
            config=PipelineConfig(
                min_modality_completeness=0.5,
                min_joint_completeness=0.5,
                anomaly_modalities=(),
                range_modalities=(),
                modality_ranges={"imu_wx": (-20.0, 20.0), "imu_az": (-200.0, 200.0)},
            ),
        )
        self.assertEqual(rep.modality_results["imu_wx"].valid_mask, [True, False, True])
        self.assertEqual(rep.modality_results["imu_az"].valid_mask, [True, True, True])

    def test_uniform_full_trajectory_visual_sampling_when_capped(self):
        mav0_dir = REPO_ROOT / "tests" / "fixtures" / "euroc_mini" / "mav0"
        rows = [
            line.split(",")
            for line in (mav0_dir / "cam0" / "data.csv").read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        ts = [int(r[0].strip()) for r in rows]
        fnames = [r[1].strip() for r in rows]

        # stride=1 has 51 candidates > max_images=6 -> must span [0..50] uniformly (catching frame 40 & 50!)
        vis = audit_euroc_camera_frames(mav0_dir, ts, fnames, image_stride=1, max_images=6)
        self.assertEqual(vis.camera_frames_checked, 6)
        self.assertEqual(vis.checked_indices, [0, 10, 20, 30, 40, 50])
        self.assertEqual(vis.blurry_indices, [40])
        self.assertEqual(vis.bad_exposure_indices, [50])

        # max_images=1 picks the first candidate cleanly
        vis_one = audit_euroc_camera_frames(mav0_dir, ts, fnames, image_stride=5, max_images=1)
        self.assertEqual(vis_one.checked_indices, [0])


class TestEurocMiniEndToEnd(unittest.TestCase):
    """L3 End-to-End integration test: euroc_mini ASL -> C++ euroc_eval -> Python -> Markdown."""

    def test_euroc_mini_full_pipeline_and_report(self):
        binary = _locate_euroc_eval()
        require = os.environ.get("ROBO_REQUIRE_HARNESS", "0") == "1"
        if binary is None:
            msg = "euroc_eval binary not found (set ROBO_EUROC_EVAL or build target euroc_eval)"
            if require:
                raise AssertionError(msg)
            self.skipTest(msg)

        mav0_dir = REPO_ROOT / "tests" / "fixtures" / "euroc_mini" / "mav0"
        with tempfile.TemporaryDirectory(prefix="robo_euroc_test_") as tmp_str:
            tmp = Path(tmp_str)
            pipe_json = tmp / "pipeline.json"
            metrics_json = tmp / "metrics.json"
            report_md = tmp / "report.md"

            proc = subprocess.run(
                [
                    str(binary),
                    "--mav0", str(mav0_dir),
                    "--out-pipeline", str(pipe_json),
                    "--out-metrics", str(metrics_json),
                    "--sequence", "euroc_mini",
                    "--sync-tol-ms", "10",
                    "--max-gap-ms", "25",
                    "--bench-runs", "3",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"euroc_eval failed:\n{proc.stderr}")

            # Verify valid JSON (zero NaN/Inf tokens)
            raw_pipe_text = pipe_json.read_text(encoding="utf-8")
            raw_metrics_text = metrics_json.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_pipe_text)
            self.assertNotIn("Infinity", raw_pipe_text)
            self.assertNotIn("NaN", raw_metrics_text)
            self.assertNotIn("Infinity", raw_metrics_text)

            metrics = json.loads(raw_metrics_text)
            qa_by_name = {s["stream_name"]: s for s in metrics["streams_qa"]}
            self.assertEqual(qa_by_name["cam0"]["total_samples"], 51)
            self.assertEqual(qa_by_name["imu0"]["total_samples"], 500)
            self.assertEqual(qa_by_name["imu0"]["estimated_dropped_frames"], 1)
            self.assertGreater(qa_by_name["imu0"]["peak_sliding_drop_rate"], 0.0)

            sync = metrics["sync"]
            self.assertTrue(sync["b01_b02_b03_benchmark"]["parity_ok"])
            self.assertTrue(sync["stereo_available"])
            self.assertEqual(sync["stereo_b06_matched"], 51)
            self.assertGreaterEqual(sync["b05_half_open_imu_windows"]["underfilled_windows"], 1)
            # B07 strict coverage: 47/51 (frames 2..48 covered by GT), distinct from camera-anchored IMU 51/51
            self.assertEqual(sync["b07_strict"]["denominator_cam0_frames"], 51)
            self.assertEqual(sync["b07_strict"]["matched_groups"], 47)
            # B07 GreedyMinSpan preserves full 47/51 coverage while achieving authentic ~0.15ms span
            # (only the 1 intentionally dropped IMU frame in euroc_mini has a 5ms span, lifting P99 to ~2.7ms)
            self.assertEqual(sync["b07_greedy_min_span"]["matched_groups"], 47)
            self.assertLess(sync["b07_greedy_min_span"]["span_ms"]["p95"], 0.2)
            self.assertLess(
                sync["b07_greedy_min_span"]["span_ms"]["p99"],
                sync["b07_strict"]["span_ms"]["p99"],
            )
            self.assertAlmostEqual(sync["camera_anchored"]["imu_coverage"], 1.0)
            self.assertEqual(sync["camera_anchored"]["gt_interpolation_valid"], 47)

            # Experiment B: controllable clock perturbation recovery (all 5 cases, including noisy 0.2ms)
            exp_b = {c["name"]: c for c in metrics["clock_experiments"]["experiment_b_perturbation_recovery"]}
            self.assertLess(exp_b["fixed_offset_c01"]["val_rmse_ms"], 1e-6)
            self.assertLess(exp_b["linear_drift_c02"]["drift_error_ppm"], 1e-3)
            self.assertLess(exp_b["joint_configured"]["offset_error_ms"], 1e-4)
            self.assertLess(exp_b["joint_configured"]["val_rmse_ms"], 1e-3)
            self.assertLess(exp_b["joint_negative"]["drift_error_ppm"], 1e-3)
            self.assertLess(exp_b["joint_negative"]["val_rmse_ms"], 1e-3)
            self.assertAlmostEqual(exp_b["joint_noisy_0p2ms"]["injected_noise_std_ms"], 0.2)
            self.assertGreater(exp_b["joint_noisy_0p2ms"]["val_rmse_ms"], 0.1)
            self.assertLess(exp_b["joint_noisy_0p2ms"]["val_rmse_ms"], 0.35)

            # Two-fold hold-out pose interpolation consistency
            ho = metrics["holdout_pose_interpolation"]
            self.assertTrue(ho["position_available"] and ho["orientation_available"])
            self.assertGreater(ho["fold_a_evaluated"], 200)
            self.assertGreater(ho["fold_b_evaluated"], 200)
            self.assertEqual(ho["rejected_position_d05"], 0)
            self.assertLess(ho["position_error_mm"]["p99"], 1.0)
            # Sinusoidal yaw curvature (dt=10ms) analytical SLERP midpoint error is ~0.00377 deg
            self.assertLess(ho["orientation_error_deg"]["p99"], 0.01)

            # Run Python evaluation & Markdown report
            eval_res = run_euroc_evaluation(
                pipe_json,
                metrics_json,
                mav0_dir=mav0_dir,
                out_report_md=report_md,
                image_stride=10,
                max_images=100,
            )
            self.assertTrue(eval_res.pipeline_report.passed_gate)
            # Sampled PNG audit: stride=10 -> indices [0, 10, 20, 30, 40, 50] -> 6/51 checked, 45 unchecked
            vis = eval_res.visual_summary
            self.assertEqual(vis.camera_frames_total, 51)
            self.assertEqual(vis.camera_frames_checked, 6)
            self.assertEqual(vis.camera_frames_unchecked, 45)
            self.assertEqual(vis.blurry_indices, [40])
            self.assertEqual(vis.bad_exposure_indices, [50])
            self.assertEqual(vis.filename_mismatch_indices, [])

            # Motion episode: [10, 40) lies cleanly inside valid segment [2, 40) (40 is blurry, 0..1 & 49..50 are GT gaps)
            self.assertEqual([(e.start_idx, e.end_idx) for e in eval_res.pipeline_report.episodes], [(10, 40)])
            for ep in eval_res.pipeline_report.episodes:
                self.assertTrue(
                    any(
                        s.start_idx <= ep.start_idx and ep.end_idx <= s.end_idx
                        for s in eval_res.pipeline_report.valid_segments
                    )
                )
            self.assertTrue(report_md.is_file())
            md_text = report_md.read_text(encoding="utf-8")
            self.assertIn("EuRoC MAV 数据集实战评测报告", md_text)
            self.assertIn("B07 严格多路（最小跨度）", md_text)
            self.assertIn("joint_noisy_0p2ms", md_text)
            self.assertIn("抽检帧区间 `[0..50]`", md_text)
            self.assertIn("未评估帧 `45` 帧不计为视觉合格", md_text)
            self.assertIn("`[10, 40)`", md_text)


if __name__ == "__main__":
    unittest.main()
