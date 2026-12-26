"""L4 End-to-End Pipeline Validation (C++ pipeline_harness -> JSON -> Python QA/Episode).

Covers T01-T11 fault-injection scenarios, the combined multi-fault scenario (COMBO),
and standalone JSON contract validation tests.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.qa_pipeline import (  # noqa: E402
    FrameQualityFlag,
    PipelineConfig,
    evaluate_anomaly_detector,
    run_episode_pipeline,
)


def _locate_harness() -> Optional[Path]:
    env_path = os.environ.get("ROBO_PIPELINE_HARNESS")
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    for candidate in (
        REPO_ROOT / "build-tests" / "pipeline_harness",
        REPO_ROOT / "build-ci" / "pipeline_harness",
        REPO_ROOT / "build" / "pipeline_harness",
    ):
        if candidate.is_file():
            return candidate
    return None


class TestPipelineJsonContract(unittest.TestCase):
    """Standalone JSON contract tests that do not require the C++ binary."""

    def _valid_payload(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "scenario": "CONTRACT_OK",
            "seed": 42,
            "target_timestamps_ns": [0, 33_333_333, 66_666_666],
            "modalities": {
                "joint_state": {
                    "quality": ["RAW", "INTERPOLATED", "RAW"],
                    "values": [0.1, 0.2, 0.3],
                },
                "imu": {
                    "quality": ["RAW", "INTERPOLATED", "RAW"],
                    "values": [1.0, 0.99, 0.98],
                },
            },
            "episode_states": ["START", "RUNNING", "END"],
            "camera_frame_checks": [
                {
                    "frame_idx": 1,
                    "gray_image": [[128.0] * 4 for _ in range(4)],  # blurry constant image
                }
            ],
            "expected": {"required_modalities": ["joint_state", "imu"]},
        }

    def test_valid_payload_and_visual_blur_feedback(self):
        rep = run_episode_pipeline(self._valid_payload())
        self.assertEqual(rep.scenario, "CONTRACT_OK")
        self.assertEqual(rep.blurry_indices, [1])
        self.assertEqual(rep.bad_exposure_indices, [])
        # Visual defect on frame 1 causes joint validity [True, False, True] -> 2/3 < 0.90
        self.assertEqual(rep.completeness.joint_valid_mask, [True, False, True])
        self.assertFalse(rep.passed_gate)
        self.assertEqual(len(rep.episodes), 1)

    def test_contract_validation_rejects_malformed_payloads(self):
        base = self._valid_payload()
        bad_payloads = [
            "not a dict",
            {**base, "schema_version": 2},
            {**base, "schema_version": True},
            {**base, "scenario": ""},
            {**base, "seed": -1},
            {**base, "target_timestamps_ns": []},
            {**base, "target_timestamps_ns": [10, 5, 20]},
            {**base, "modalities": {}},
            {
                **base,
                "modalities": {
                    "joint_state": {"quality": ["RAW"], "values": [0.1, 0.2, 0.3]},
                },
            },
            {
                **base,
                "modalities": {
                    "joint_state": {"quality": ["RAW", "BAD", "RAW"], "values": [0.1, 0.2, 0.3]},
                },
            },
            {
                **base,
                "modalities": {
                    "joint_state": {"quality": ["RAW", "RAW", "RAW"], "values": [0.1, True, 0.3]},
                },
            },
            {**base, "episode_states": ["START", "INVALID_STATE", "END"]},
            {
                **base,
                "camera_frame_checks": [{"frame_idx": 99, "gray_image": [[100] * 3] * 3}],
            },
        ]
        for i, bad in enumerate(bad_payloads):
            with self.subTest(case=i), self.assertRaises(ValueError):
                run_episode_pipeline(bad)  # type: ignore[arg-type]


class TestPipelineL4EndToEnd(unittest.TestCase):
    """L4 End-to-End tests driving the compiled C++ pipeline_harness across T01-T11 + COMBO."""

    _artifacts: Dict[str, Dict[str, Any]] = {}
    _tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    _skip_reason: Optional[str] = None

    @classmethod
    def setUpClass(cls) -> None:
        harness = _locate_harness()
        require = os.environ.get("ROBO_REQUIRE_HARNESS", "0") == "1"
        if harness is None:
            msg = (
                "C++ pipeline_harness binary not found "
                "(set ROBO_PIPELINE_HARNESS or build target pipeline_harness)"
            )
            if require:
                raise AssertionError(msg)
            cls._skip_reason = msg
            return

        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="robo_e2e_")
        proc = subprocess.run(
            [str(harness), "--scenario", "ALL", "--check", "--out", cls._tmp_dir.name],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"pipeline_harness failed (exit {proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

        out_path = Path(cls._tmp_dir.name)
        for name in (
            "T01", "T02", "T03", "T04", "T05", "T06",
            "T07", "T08", "T09", "T10", "T11", "COMBO",
        ):
            json_file = out_path / f"scenario_{name}.json"
            if not json_file.is_file():
                raise AssertionError(f"missing expected scenario artifact: {json_file}")
            cls._artifacts[name] = json.loads(json_file.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def setUp(self) -> None:
        if self._skip_reason is not None:
            self.skipTest(self._skip_reason)

    def _run_scenario(self, name: str):
        payload = self._artifacts[name]
        exp = payload["expected"]
        cfg = PipelineConfig(
            require_unique_source=exp["require_unique_source"],
            bridge_short_gaps=exp["bridge_short_gaps"],
        )
        return payload, run_episode_pipeline(payload, config=cfg)

    def test_l4_t01_normal_acquisition(self):
        _, rep = self._run_scenario("T01")
        self.assertTrue(rep.passed_gate)
        self.assertEqual(rep.completeness.joint_completeness_rate, 1.0)
        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertEqual([(s.start_idx, s.end_idx) for s in rep.valid_segments], [(0, 300)])
        self.assertEqual(len(rep.episodes), 1)
        self.assertEqual((rep.episodes[0].start_idx, rep.episodes[0].end_idx), (0, 300))
        allowed = {FrameQualityFlag.RAW, FrameQualityFlag.INTERPOLATED}
        for mod in rep.modality_results.values():
            self.assertTrue(all(f in allowed for f in mod.quality_flags))

    def test_l4_t02_random_delay_jitter(self):
        payload, rep = self._run_scenario("T02")
        self.assertTrue(0.8 <= payload["qa"]["jitter_std_ms"] <= 1.2)
        self.assertEqual(payload["qa"]["estimated_dropped_frames"], 0)
        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertTrue(rep.passed_gate)
        self.assertEqual(len(rep.valid_segments), 1)

    def test_l4_t03_out_of_order_matches_t01(self):
        _, rep_t01 = self._run_scenario("T01")
        _, rep_t03 = self._run_scenario("T03")
        self.assertEqual(rep_t03.passed_gate, rep_t01.passed_gate)
        self.assertEqual(rep_t03.valid_segments, rep_t01.valid_segments)
        self.assertEqual(rep_t03.episodes, rep_t01.episodes)
        self.assertEqual(
            rep_t03.modality_results["joint_state"].quality_flags,
            rep_t01.modality_results["joint_state"].quality_flags,
        )
        self.assertEqual(
            self._artifacts["T03"]["modalities"]["joint_state"]["values"],
            self._artifacts["T01"]["modalities"]["joint_state"]["values"],
        )

    def test_l4_t04_random_packet_drop(self):
        _, rep = self._run_scenario("T04")
        joint_flags = rep.modality_results["joint_state"].quality_flags
        self.assertIn(FrameQualityFlag.INTERPOLATED, joint_flags)
        self.assertNotIn(FrameQualityFlag.MISSING, joint_flags)
        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertTrue(rep.passed_gate)

    def test_l4_t05_contiguous_outage_hard_cut(self):
        payload, rep = self._run_scenario("T05")
        expected_missing = payload["expected"]["missing_indices"]
        joint_flags = rep.modality_results["joint_state"].quality_flags
        for idx in expected_missing:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.MISSING))
        self.assertEqual(len(rep.hard_cut_segments), 1)
        self.assertEqual(rep.hard_cut_segments[0].duration_ns, 300_000_000)
        self.assertEqual(
            [(s.start_idx, s.end_idx) for s in rep.valid_segments],
            [(0, 121), (129, 300)],
        )

    def test_l4_t06_duplicate_dedup_matches_t01(self):
        _, rep_t01 = self._run_scenario("T01")
        _, rep_t06 = self._run_scenario("T06")
        self.assertEqual(rep_t06.passed_gate, rep_t01.passed_gate)
        self.assertEqual(rep_t06.valid_segments, rep_t01.valid_segments)
        self.assertEqual(rep_t06.episodes, rep_t01.episodes)
        self.assertEqual(
            self._artifacts["T06"]["modalities"]["joint_state"]["values"],
            self._artifacts["T01"]["modalities"]["joint_state"]["values"],
        )

    def test_l4_t07_fixed_clock_offset(self):
        payload, rep = self._run_scenario("T07")
        self.assertTrue(payload["calibration"]["applied"])
        self.assertEqual(payload["sync"]["max_error_ms"], 0.0)
        self.assertTrue(rep.passed_gate)
        self.assertEqual([(s.start_idx, s.end_idx) for s in rep.valid_segments], [(0, 300)])

    def test_l4_t08_clock_drift_calibration(self):
        payload, rep = self._run_scenario("T08")
        self.assertTrue(payload["calibration"]["applied"])
        self.assertLess(abs(payload["calibration"]["slope"] - (1.0 + 2.5e-4)), 1e-5)
        self.assertLess(payload["sync"]["p99_error_ms"], 1.0)
        self.assertTrue(rep.passed_gate)

    def test_l4_t09_value_spikes_vs_real_step(self):
        payload, rep = self._run_scenario("T09")
        expected_spikes = payload["expected"]["spike_indices"]
        mad_res = rep.modality_results["joint_state"].anomaly_result
        self.assertIsNotNone(mad_res)
        assert mad_res is not None
        eval_res = evaluate_anomaly_detector(
            "MAD",
            predicted_indices=mad_res.anomaly_indices,
            ground_truth_indices=expected_spikes,
            total_count=rep.total_frames,
        )
        self.assertEqual(eval_res.detection_rate, 1.0)
        self.assertLessEqual(eval_res.false_positive_rate, 0.01)

        joint_flags = rep.modality_results["joint_state"].quality_flags
        joint_mask = rep.modality_results["joint_state"].valid_mask
        for idx in expected_spikes:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.OUTLIER))
            self.assertFalse(joint_mask[idx])

        # Bridged short single-frame outlier gaps keep 1 continuous segment [0, 300)
        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertEqual(len(rep.valid_segments), 1)
        self.assertEqual((rep.valid_segments[0].start_idx, rep.valid_segments[0].end_idx), (0, 300))
        self.assertEqual(rep.valid_segments[0].missing_frame_count, len(expected_spikes))
        self.assertTrue(rep.passed_gate)

    def test_l4_t10_multi_rate_resampling_and_unique_source(self):
        _, rep = self._run_scenario("T10")
        self.assertTrue(rep.passed_gate)
        self.assertEqual(set(rep.modality_results.keys()), {"joint_state", "imu", "action"})
        for mod_name in ("joint_state", "imu", "action"):
            self.assertTrue(all(rep.modality_results[mod_name].valid_mask))
        act_flags = rep.modality_results["action"].quality_flags
        self.assertEqual(sum(f == FrameQualityFlag.RAW for f in act_flags), 100)
        self.assertEqual(sum(f == FrameQualityFlag.ZOH for f in act_flags), 200)

    def test_l4_t11_multi_stream_desync_rejected(self):
        payload, rep = self._run_scenario("T11")
        self.assertEqual(payload["sync"]["multi_stream_groups"], 0)
        self.assertEqual(rep.completeness.joint_valid_frames, 0)
        self.assertEqual(rep.completeness.joint_completeness_rate, 0.0)
        self.assertFalse(rep.passed_gate)
        self.assertEqual(rep.valid_segments, [])

    def test_l4_combo_multi_fault_end_to_end(self):
        payload, rep = self._run_scenario("COMBO")
        exp = payload["expected"]
        self.assertTrue(rep.passed_gate)
        self.assertEqual(len(rep.hard_cut_segments), exp["hard_cut_count"])
        self.assertEqual(
            [(s.start_idx, s.end_idx) for s in rep.valid_segments],
            [tuple(seg) for seg in exp["valid_segments"]],
        )
        mad_res = rep.modality_results["joint_state"].anomaly_result
        self.assertIsNotNone(mad_res)
        assert mad_res is not None
        self.assertEqual(mad_res.anomaly_indices, exp["spike_indices"])
        joint_flags = rep.modality_results["joint_state"].quality_flags
        for idx in exp["missing_indices"]:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.MISSING))
        for idx in exp["spike_indices"]:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.OUTLIER))
        self.assertEqual(len(rep.episodes), exp["episode_count"])


if __name__ == "__main__":
    unittest.main()
