"""L4 End-to-End Pipeline Validation (C++ pipeline_harness -> JSON -> Python QA/Episode).

Covers T01-T11 fault-injection scenarios, the combined multi-fault scenario (COMBO),
Episode/segment consistency invariants, sync metadata gating, and standalone JSON
contract validation tests.
"""

import json
import math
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
    PipelineReport,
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


def _default_metadata(n: int = 3) -> Dict[str, Any]:
    return {
        "qa": {
            "total_samples": n,
            "is_monotonic": True,
            "backward_jumps": 0,
            "duplicates": 0,
            "actual_freq_hz": 30.0,
            "jitter_std_ms": 0.0,
            "estimated_dropped_frames": 0,
            "drop_gap_count": 0,
        },
        "calibration": {
            "applied": False,
            "slope": 1.0,
            "drift_ppm": 0.0,
            "rmse_ms": 0.0,
        },
        "sync": {
            "matched_count": n,
            "match_rate": 1.0,
            "p99_error_ms": 0.0,
            "max_error_ms": 0.0,
            "multi_stream_groups": n,
        },
    }


class TestPipelineJsonContract(unittest.TestCase):
    """Standalone JSON contract, metadata gating, and episode-clipping tests."""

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
            **_default_metadata(3),
        }

    def test_valid_payload_and_visual_blur_feedback(self):
        rep = run_episode_pipeline(
            self._valid_payload(),
            config=PipelineConfig(required_modalities=("joint_state", "imu")),
        )
        self.assertEqual(rep.scenario, "CONTRACT_OK")
        self.assertEqual(rep.blurry_indices, [1])
        self.assertEqual(rep.bad_exposure_indices, [])
        # Visual defect on frame 1 causes joint validity [True, False, True] -> 2/3 < 0.90
        self.assertEqual(rep.completeness.joint_valid_mask, [True, False, True])
        self.assertFalse(rep.passed_gate)
        # Gate failure must emit 0 usable episodes while preserving raw_episodes for diagnostics
        self.assertEqual(rep.episodes, [])
        self.assertEqual(len(rep.raw_episodes), 1)

    def test_sync_gate_boundaries_and_metadata_validation(self):
        base = self._valid_payload()
        base["camera_frame_checks"] = []

        # Exact sync threshold equality passes (>=)
        exact_sync = {
            **base,
            "sync": {
                "matched_count": 2,
                "match_rate": 0.9,
                "p99_error_ms": 0.5,
                "max_error_ms": 1.0,
                "multi_stream_groups": 1,
            },
        }
        rep_eq = run_episode_pipeline(
            exact_sync,
            config=PipelineConfig(min_sync_match_rate=0.9, min_multi_stream_groups=1),
        )
        self.assertTrue(rep_eq.sync_gate_passed)
        self.assertTrue(rep_eq.passed_gate)
        self.assertEqual(len(rep_eq.episodes), 1)

        # Tampering match_rate=0 or multi_stream_groups=0 blocks admission and clears episodes
        bad_rate = {**base, "sync": {**base["sync"], "match_rate": 0.0}}
        rep_bad_rate = run_episode_pipeline(bad_rate)
        self.assertFalse(rep_bad_rate.sync_gate_passed)
        self.assertFalse(rep_bad_rate.passed_gate)
        self.assertEqual(rep_bad_rate.episodes, [])

        bad_groups = {**base, "sync": {**base["sync"], "multi_stream_groups": 0}}
        rep_bad_groups = run_episode_pipeline(bad_groups)
        self.assertFalse(rep_bad_groups.sync_gate_passed)
        self.assertFalse(rep_bad_groups.passed_gate)
        self.assertEqual(rep_bad_groups.episodes, [])

        # Setting sync thresholds to None disables sync gating explicitly
        rep_disabled = run_episode_pipeline(
            {**base, "sync": {**base["sync"], "match_rate": 0.0, "multi_stream_groups": 0}},
            config=PipelineConfig(min_sync_match_rate=None, min_multi_stream_groups=None),
        )
        self.assertTrue(rep_disabled.sync_gate_passed)
        self.assertTrue(rep_disabled.passed_gate)

    def test_episode_inside_gap_not_emitted(self):
        # 6 frames (50ms step): frames 2..3 are INVALID_GAP (150ms > 100ms hard cut).
        # Raw Episode 0 = [0, 2) (valid), Episode 1 = [2, 4) (entirely inside gap!), Episode 2 = [4, 6) (valid).
        ts = [i * 50_000_000 for i in range(6)]
        payload = {
            "schema_version": 1,
            "scenario": "EP_IN_GAP",
            "seed": 1,
            "target_timestamps_ns": ts,
            "modalities": {
                "joint_state": {
                    "quality": ["RAW", "RAW", "INVALID_GAP", "INVALID_GAP", "RAW", "RAW"],
                    "values": [0.0, 0.1, None, None, 0.2, 0.3],
                },
                "imu": {
                    "quality": ["RAW"] * 6,
                    "values": [1.0] * 6,
                },
            },
            "episode_states": ["START", "END", "START", "END", "START", "END"],
            **_default_metadata(6),
        }
        rep = run_episode_pipeline(
            payload,
            config=PipelineConfig(
                min_modality_completeness=0.5,
                min_joint_completeness=0.5,
                anomaly_modalities=(),
            ),
        )
        self.assertTrue(rep.passed_gate)
        self.assertEqual(len(rep.raw_episodes), 3)
        # Middle episode [2, 4) lies completely inside gap and must NOT be emitted
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], [(0, 2), (4, 6)])
        self.assertEqual([e.episode_id for e in rep.episodes], [0, 1])

    def test_bridged_episode_filtered_by_valid_frame_count(self):
        # 5 frames (10ms step): [True, False, True, False, True] -> total span 5 frames,
        # bridged single ValidSegment [0, 5) has ONLY 3 valid frames (2 missing).
        ts = [i * 10_000_000 for i in range(5)]
        payload = {
            "schema_version": 1,
            "scenario": "BRIDGED_MIN_EP",
            "seed": 2,
            "target_timestamps_ns": ts,
            "modalities": {
                "joint_state": {
                    "quality": ["RAW", "INVALID_GAP", "RAW", "INVALID_GAP", "RAW"],
                    "values": [0.1, None, 0.2, None, 0.3],
                },
                "imu": {
                    "quality": ["RAW"] * 5,
                    "values": [1.0] * 5,
                },
            },
            "episode_states": ["START", "RUNNING", "RUNNING", "RUNNING", "END"],
            **_default_metadata(5),
        }
        # min_episode_frames=4 must reject [0, 5) because it only has 3 valid frames (despite span 5)
        rep_drop = run_episode_pipeline(
            payload,
            config=PipelineConfig(
                max_gap_ns=50_000_000,
                bridge_short_gaps=True,
                min_episode_frames=4,
                min_modality_completeness=0.5,
                min_joint_completeness=0.5,
                anomaly_modalities=(),
            ),
        )
        self.assertTrue(rep_drop.passed_gate)
        self.assertEqual(len(rep_drop.valid_segments), 1)
        self.assertEqual(rep_drop.episodes, [])

        # min_episode_frames=3 keeps the bridged episode
        rep_keep = run_episode_pipeline(
            payload,
            config=PipelineConfig(
                max_gap_ns=50_000_000,
                bridge_short_gaps=True,
                min_episode_frames=3,
                min_modality_completeness=0.5,
                min_joint_completeness=0.5,
                anomaly_modalities=(),
            ),
        )
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep_keep.episodes], [(0, 5)])

    def test_required_modalities_precedence_and_expected_ignored(self):
        base = self._valid_payload()
        base["camera_frame_checks"] = []

        # 1) Explicit required_modalities overrides config.required_modalities
        cfg_missing = PipelineConfig(required_modalities=("joint_state", "imu", "lidar"))
        rep_cfg_fail = run_episode_pipeline(base, config=cfg_missing)
        self.assertFalse(rep_cfg_fail.passed_gate)
        self.assertEqual(rep_cfg_fail.completeness.missing_required_modalities, ["lidar"])

        rep_explicit_override = run_episode_pipeline(
            base, config=cfg_missing, required_modalities=("joint_state", "imu")
        )
        self.assertTrue(rep_explicit_override.passed_gate)

        # 2) Both None -> allows admission with no extra required-modality list
        rep_none = run_episode_pipeline(base, config=PipelineConfig(required_modalities=None))
        self.assertTrue(rep_none.passed_gate)

        # 3) Deleting or tampering payload['expected'] has zero effect on admission
        tampered = {
            **base,
            "expected": {
                "required_modalities": ["nonexistent_sensor"],
                "passed_gate": False,
            },
        }
        rep_tampered = run_episode_pipeline(tampered, config=PipelineConfig(required_modalities=None))
        self.assertEqual(rep_tampered, rep_none)

    def test_contract_validation_rejects_malformed_payloads(self):
        base = self._valid_payload()
        base["camera_frame_checks"] = []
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
            # Missing or malformed metadata blocks (qa / calibration / sync)
            {k: v for k, v in base.items() if k != "qa"},
            {k: v for k, v in base.items() if k != "calibration"},
            {k: v for k, v in base.items() if k != "sync"},
            {**base, "qa": "illegal_string"},
            {**base, "qa": {**base["qa"], "total_samples": True}},
            {**base, "qa": {**base["qa"], "jitter_std_ms": math.nan}},
            {**base, "calibration": {**base["calibration"], "slope": 0.0}},
            {**base, "calibration": {**base["calibration"], "rmse_ms": math.inf}},
            {**base, "sync": {**base["sync"], "match_rate": 1.1}},
            {**base, "sync": {**base["sync"], "multi_stream_groups": True}},
            {**base, "sync": {**base["sync"], "p99_error_ms": -0.1}},
        ]
        for i, bad in enumerate(bad_payloads):
            with self.subTest(case=i), self.assertRaises(ValueError):
                run_episode_pipeline(bad)  # type: ignore[arg-type]

        # Invalid PipelineConfig values rejected
        for bad_cfg in (
            PipelineConfig(min_episode_frames=0),
            PipelineConfig(min_episode_frames=True),  # type: ignore[arg-type]
            PipelineConfig(min_sync_match_rate=math.nan),
            PipelineConfig(min_sync_match_rate=1.5),
            PipelineConfig(min_multi_stream_groups=True),  # type: ignore[arg-type]
            PipelineConfig(min_multi_stream_groups=-1),
        ):
            with self.assertRaises(ValueError):
                run_episode_pipeline(base, config=bad_cfg)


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

    def _assert_episode_segment_consistency(
        self, payload: Dict[str, Any], rep: PipelineReport
    ) -> None:
        """Universal L4 invariant: episodes must respect passed_gate, valid_segments, and hard cuts."""
        ts = payload["target_timestamps_ns"]
        # Sync match_rate denominator is strictly target frame count (B07 coverage)
        self.assertAlmostEqual(
            payload["sync"]["match_rate"],
            payload["sync"]["multi_stream_groups"] / len(ts),
            places=12,
        )
        if not rep.passed_gate:
            self.assertEqual(rep.episodes, [])
            return

        for expected_id, ep in enumerate(rep.episodes):
            self.assertEqual(ep.episode_id, expected_id)
            self.assertLess(ep.start_idx, ep.end_idx)
            self.assertEqual(ep.duration_ns, ts[ep.end_idx - 1] - ts[ep.start_idx])
            # Must be strictly contained in some ValidSegment
            contained = any(
                seg.start_idx <= ep.start_idx and ep.end_idx <= seg.end_idx
                for seg in rep.valid_segments
            )
            self.assertTrue(contained, f"Episode {ep} not contained in any ValidSegment")
            # Must never overlap any hard cut
            for cut in rep.hard_cut_segments:
                overlaps = max(ep.start_idx, cut.start_idx) < min(ep.end_idx, cut.end_idx)
                self.assertFalse(overlaps, f"Episode {ep} overlaps hard cut {cut}")
            # Endpoints must be valid frames
            self.assertTrue(rep.completeness.joint_valid_mask[ep.start_idx])
            self.assertTrue(rep.completeness.joint_valid_mask[ep.end_idx - 1])

    def _run_scenario(self, name: str):
        payload = self._artifacts[name]
        exp = payload["expected"]
        cfg = PipelineConfig(
            required_modalities=tuple(exp["required_modalities"]),
            require_unique_source=exp["require_unique_source"],
            bridge_short_gaps=exp["bridge_short_gaps"],
        )
        rep = run_episode_pipeline(payload, config=cfg)
        self._assert_episode_segment_consistency(payload, rep)
        return payload, rep

    def test_l4_t01_normal_acquisition(self):
        _, rep = self._run_scenario("T01")
        self.assertTrue(rep.passed_gate)
        self.assertTrue(rep.sync_gate_passed)
        self.assertEqual(rep.completeness.joint_completeness_rate, 1.0)
        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertEqual([(s.start_idx, s.end_idx) for s in rep.valid_segments], [(0, 300)])
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], [(0, 300)])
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
        self.assertEqual(len(rep.episodes), 1)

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
        self.assertEqual(len(rep.episodes), 1)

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
        # Episode must be split cleanly across the 300ms hard cut into 2 usable slices
        self.assertEqual(
            [(e.start_idx, e.end_idx) for e in rep.episodes],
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
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], [(0, 300)])

    def test_l4_t08_clock_drift_calibration(self):
        payload, rep = self._run_scenario("T08")
        self.assertTrue(payload["calibration"]["applied"])
        self.assertLess(abs(payload["calibration"]["slope"] - (1.0 + 2.5e-4)), 1e-5)
        self.assertLess(payload["sync"]["p99_error_ms"], 1.0)
        self.assertTrue(rep.passed_gate)
        self.assertEqual(len(rep.episodes), 1)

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

        self.assertEqual(len(rep.hard_cut_segments), 0)
        self.assertEqual(len(rep.valid_segments), 1)
        self.assertEqual((rep.valid_segments[0].start_idx, rep.valid_segments[0].end_idx), (0, 300))
        self.assertEqual(rep.valid_segments[0].missing_frame_count, len(expected_spikes))
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], [(0, 300)])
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
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], [(0, 300)])

    def test_l4_t11_multi_stream_desync_rejected(self):
        payload, rep = self._run_scenario("T11")
        self.assertEqual(payload["sync"]["multi_stream_groups"], 0)
        self.assertFalse(rep.sync_gate_passed)
        self.assertEqual(rep.completeness.joint_valid_frames, 0)
        self.assertEqual(rep.completeness.joint_completeness_rate, 0.0)
        self.assertFalse(rep.passed_gate)
        self.assertEqual(rep.valid_segments, [])
        self.assertEqual(rep.episodes, [])

    def test_l4_combo_multi_fault_end_to_end(self):
        payload, rep = self._run_scenario("COMBO")
        exp = payload["expected"]
        self.assertTrue(rep.passed_gate)
        self.assertTrue(rep.sync_gate_passed)
        self.assertEqual(len(rep.hard_cut_segments), exp["hard_cut_count"])
        expected_segs = [tuple(seg) for seg in exp["valid_segments"]]
        self.assertEqual([(s.start_idx, s.end_idx) for s in rep.valid_segments], expected_segs)
        # Episodes must be clipped into 2 slices matching valid_segments, never crossing hard cut
        self.assertEqual([(e.start_idx, e.end_idx) for e in rep.episodes], expected_segs)
        self.assertEqual(len(rep.episodes), exp["episode_count"])
        mad_res = rep.modality_results["joint_state"].anomaly_result
        self.assertIsNotNone(mad_res)
        assert mad_res is not None
        self.assertEqual(mad_res.anomaly_indices, exp["spike_indices"])
        joint_flags = rep.modality_results["joint_state"].quality_flags
        for idx in exp["missing_indices"]:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.MISSING))
        for idx in exp["spike_indices"]:
            self.assertTrue(bool(joint_flags[idx] & FrameQualityFlag.OUTLIER))


if __name__ == "__main__":
    unittest.main()
