"""Tests for LeRobot v2.0/v2.1 loader, zero-dep MP4 container inspector,
E09 angle-wrap/discrete constraints, tiered admission policies, and full L3 E2E audit.
"""

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.qa_pipeline import (  # noqa: E402
    ChannelConstraint,
    LeRobotAuditConfig,
    audit_mp4_container,
    build_synthetic_mp4_container_bytes,
    default_6dof_arm_constraints,
    default_pusht_2d_constraints,
    load_lerobot_dataset_meta,
    load_lerobot_episode,
    run_lerobot_audit,
)


def _locate_lerobot_eval() -> Optional[Path]:
    env_p = os.environ.get("ROBO_LEROBOT_EVAL")
    if env_p:
        p = Path(env_p)
        return p if p.is_file() else None
    for cand in (
        REPO_ROOT / "build-tests" / "lerobot_eval",
        REPO_ROOT / "build-ci" / "lerobot_eval",
        REPO_ROOT / "build" / "lerobot_eval",
    ):
        if cand.is_file():
            return cand
    return None


class TestMp4ContainerInspector(unittest.TestCase):
    def test_valid_multitrack_64bit_and_ctts_containers(self):
        with tempfile.TemporaryDirectory(prefix="robo_mp4_ok_") as tmp_s:
            tmp = Path(tmp_s)
            # Multi-track (audio + video), 64-bit largesize boxes + co64 + ctts + identity elst
            mp4 = tmp / "multi64.mp4"
            mp4.write_bytes(
                build_synthetic_mp4_container_bytes(
                    frame_count=30,
                    fps=30,
                    include_audio_track=True,
                    use_64bit_boxes=True,
                    include_ctts=True,
                    include_identity_elst=True,
                )
            )
            res = audit_mp4_container(mp4, expected_frame_count=30, fps=30.0, tabular_span_s=29.0 / 30.0)
            self.assertEqual(res.status, "OK")
            self.assertEqual(res.audit_scope, "container_only")
            self.assertEqual(res.video_frame_count, 30)
            self.assertTrue(res.has_ctts)
            self.assertTrue(res.has_identity_elst)
            self.assertAlmostEqual(res.video_duration_s or 0.0, 1.0, places=6)
            self.assertAlmostEqual(res.expected_duration_full_s or 0.0, 1.0, places=6)
            self.assertAlmostEqual(res.expected_duration_span_s or 0.0, 29.0 / 30.0, places=6)

    def test_mismatch_corrupt_truncated_and_unsupported_mp4(self):
        with tempfile.TemporaryDirectory(prefix="robo_mp4_bad_") as tmp_s:
            tmp = Path(tmp_s)

            # 1. Missing file
            missing = audit_mp4_container(tmp / "absent.mp4", expected_frame_count=10, fps=30.0)
            self.assertEqual(missing.status, "MISSING")

            # 2. Frame count mismatch
            short_mp4 = tmp / "short.mp4"
            short_mp4.write_bytes(build_synthetic_mp4_container_bytes(frame_count=27, fps=30))
            mis = audit_mp4_container(short_mp4, expected_frame_count=30, fps=30.0)
            self.assertEqual(mis.status, "MISMATCH")
            self.assertEqual(mis.video_frame_count, 27)

            # 3. stts / stsz internal count mismatch -> CORRUPT
            st_bad = tmp / "st_bad.mp4"
            st_bad.write_bytes(
                build_synthetic_mp4_container_bytes(frame_count=30, fps=30, stsz_count_override=28)
            )
            cor = audit_mp4_container(st_bad, expected_frame_count=30, fps=30.0)
            self.assertEqual(cor.status, "CORRUPT")
            self.assertIn("stts", cor.detail)

            # 4. Truncated file & invalid box size -> CORRUPT
            trunc = tmp / "trunc.mp4"
            good_bytes = build_synthetic_mp4_container_bytes(frame_count=10, fps=30)
            trunc.write_bytes(good_bytes[: len(good_bytes) // 2])
            self.assertEqual(audit_mp4_container(trunc, expected_frame_count=10, fps=30.0).status, "CORRUPT")

            bad_box = tmp / "bad_box.mp4"
            bad_box.write_bytes(b"\x00\x00\x00\x04ftyp\x00\x00\x00\x00\x00\x00\x00\x00")
            self.assertEqual(audit_mp4_container(bad_box, expected_frame_count=10, fps=30.0).status, "CORRUPT")

            # 5. Unsupported fragmented (moof), edit list (elst), compact stz2 -> UNSUPPORTED
            for name, kwargs in (
                ("frag.mp4", {"include_moof": True}),
                ("elst.mp4", {"include_elst": True}),
                ("stz2.mp4", {"use_stz2": True}),
            ):
                p = tmp / name
                p.write_bytes(build_synthetic_mp4_container_bytes(frame_count=10, fps=30, **kwargs))
                u = audit_mp4_container(p, expected_frame_count=10, fps=30.0)
                self.assertEqual(u.status, "UNSUPPORTED", f"{name} should be UNSUPPORTED, got {u}")
                self.assertEqual(u.audit_scope, "container_only")


class TestLeRobotLoaderEdgeCases(unittest.TestCase):
    def test_v3_rejection_and_path_traversal_guard(self):
        with tempfile.TemporaryDirectory(prefix="robo_lr_meta_") as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "meta").mkdir()

            # 1. v3.0 explicitly rejected
            (tmp / "meta" / "info.json").write_text(
                json.dumps({"codebase_version": "v3.0", "fps": 30, "total_episodes": 1, "total_frames": 10}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "v3"):
                load_lerobot_dataset_meta(tmp)

            # 2. Path traversal template rejected
            (tmp / "meta" / "info.json").write_text(
                json.dumps({
                    "codebase_version": "v2.1",
                    "fps": 30,
                    "chunks_size": 1000,
                    "total_episodes": 1,
                    "total_frames": 1,
                    "data_path": "../escape/episode_{episode_index:06d}.jsonl",
                    "video_path": None,
                    "features": {"action": {"dtype": "float32", "shape": [2]}},
                }),
                encoding="utf-8",
            )
            (tmp / "meta" / "episodes.jsonl").write_text(
                json.dumps({"episode_index": 0, "tasks": [], "length": 1}) + "\n", encoding="utf-8"
            )
            meta = load_lerobot_dataset_meta(tmp)
            with self.assertRaisesRegex(ValueError, "escapes dataset root"):
                load_lerobot_episode(meta, 0)

    def test_missing_stats_global_v2_stats_logical_ts_and_dim_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="robo_lr_v20_") as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "meta").mkdir()
            (tmp / "data" / "chunk-000").mkdir(parents=True)
            (tmp / "meta" / "info.json").write_text(
                json.dumps({
                    "codebase_version": "v2.0",
                    "fps": 10,
                    "chunks_size": 1000,
                    "total_episodes": 1,
                    "total_frames": 2,
                    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.jsonl",
                    "video_path": None,
                    "features": {
                        "observation.state": {"dtype": "float32", "shape": [2]},
                        "action": {"dtype": "float32", "shape": [2]},
                    },
                }),
                encoding="utf-8",
            )
            (tmp / "meta" / "episodes.jsonl").write_text(
                json.dumps({"episode_index": 0, "tasks": [], "length": 2}) + "\n", encoding="utf-8"
            )
            # v2.0 global stats.json (must NOT be compared as per-episode stats)
            (tmp / "meta" / "stats.json").write_text(json.dumps({"action": {"mean": [99.0, 99.0]}}), encoding="utf-8")
            # No timestamp column -> logical_frame_index; row 1 has mismatched action dim (1 != 2)
            (tmp / "data" / "chunk-000" / "episode_000000.jsonl").write_text(
                json.dumps({"observation.state": [0.0, 0.0], "action": [0.1, 0.2], "frame_index": 0, "episode_index": 0, "index": 0}) + "\n" +
                json.dumps({"observation.state": [0.1, 0.1], "action": [0.3], "frame_index": 1, "episode_index": 0, "index": 1}) + "\n",
                encoding="utf-8",
            )
            meta = load_lerobot_dataset_meta(tmp)
            self.assertTrue(meta.has_global_stats_only)
            self.assertEqual(meta.video_mode, "no_video_stream")
            ep = load_lerobot_episode(meta, 0)
            self.assertEqual(ep.timestamp_source, "logical_frame_index")
            self.assertEqual(ep.timestamps_ns, [0, 100_000_000])
            self.assertTrue(any("action dim=1" in e for e in ep.dimension_errors))


class TestLeRobotMiniEndToEnd(unittest.TestCase):
    def _require_binary(self) -> Path:
        binary = _locate_lerobot_eval()
        require = os.environ.get("ROBO_REQUIRE_HARNESS", "0") == "1"
        if binary is None:
            msg = "lerobot_eval binary not found (build target lerobot_eval or set ROBO_LEROBOT_EVAL)"
            if require:
                raise AssertionError(msg)
            self.skipTest(msg)
        return binary

    def test_lerobot_mini_balanced_strict_custom_and_boundary(self):
        binary = self._require_binary()
        dataset = REPO_ROOT / "tests" / "fixtures" / "lerobot_mini"
        state_c, action_c = default_6dof_arm_constraints()

        with tempfile.TemporaryDirectory(prefix="robo_lr_e2e_") as tmp_s:
            tmp = Path(tmp_s)
            manifest_p = tmp / "audit_manifest.json"
            report_p = tmp / "report.md"

            # 1. Balanced policy with threshold == exact usable_episode_ratio (0.50 -> boundary PASS!)
            bal_cfg = LeRobotAuditConfig(
                policy="balanced",
                min_usable_episode_ratio=0.50,
                min_usable_frame_ratio=0.50,
                state_constraints=state_c,
                action_constraints=action_c,
                cpp_eval_binary=binary,
            )
            res_bal = run_lerobot_audit(
                dataset, config=bal_cfg, out_manifest_json=manifest_p, out_report_md=report_p
            )
            self.assertEqual(res_bal.accepted_episodes, (0, 1))
            self.assertEqual(res_bal.usable_episode_ratio, 0.50)
            self.assertTrue(res_bal.passed_gate, "exact threshold boundary 0.50 == 0.50 must pass")
            self.assertEqual(res_bal.video_audit_scope, "container_only")

            by_ep = {e.episode_index: e for e in res_bal.episodes}
            # ep0: clean PASS, discrete gripper transition NOT falsely flagged as E09 spike
            self.assertEqual(by_ep[0].status, "PASS")
            self.assertEqual(by_ep[0].reason_codes, ())
            self.assertEqual(by_ep[0].warnings, ())
            self.assertEqual(by_ep[0].video_audit_status, "OK")
            self.assertEqual(by_ep[0].stats_check_status, "MATCHED")
            self.assertTrue(by_ep[0].zoh_causality_verified)

            # ep1: balanced -> PASS with warnings + 100ms outage (2 dropped frames, 1 ZOH valid + 1 ZOH INVALID_GAP)
            self.assertEqual(by_ep[1].status, "PASS")
            self.assertIn("ACTION_RATE_SPIKE", by_ep[1].warnings)
            self.assertIn("EXCESSIVE_STATIC_RATIO", by_ep[1].warnings)
            self.assertGreater(by_ep[1].static_ratios.trailing_static_ratio, 0.40)
            self.assertEqual(by_ep[1].cpp_metrics["estimated_dropped_frames"], 2)
            self.assertGreaterEqual(by_ep[1].cpp_metrics["action_zoh_count"], 1)
            self.assertEqual(by_ep[1].zoh_invalid_gap_count, 1)

            # ep2: QUARANTINE with NON_FINITE, OUT_OF_RANGE, VIDEO_FRAME_MISMATCH
            self.assertEqual(by_ep[2].status, "QUARANTINE")
            for code in ("NON_FINITE", "OUT_OF_RANGE", "VIDEO_FRAME_MISMATCH"):
                self.assertIn(code, by_ep[2].reason_codes)

            # ep3: QUARANTINE with TIMESTAMP_BACKWARD, STATS_MISMATCH
            self.assertEqual(by_ep[3].status, "QUARANTINE")
            for code in ("TIMESTAMP_BACKWARD", "STATS_MISMATCH"):
                self.assertIn(code, by_ep[3].reason_codes)
            self.assertTrue(by_ep[3].cpp_metrics["resample_skipped_non_monotonic"])

            # Verify RFC 8259 JSON (zero NaN/Infinity) & Markdown container_only disclaimer
            raw_manifest = manifest_p.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_manifest)
            self.assertNotIn("Infinity", raw_manifest)
            md_text = report_p.read_text(encoding="utf-8")
            self.assertIn("container_only", md_text)

            # 2. Strict policy: ep1 warnings escalate to QUARANTINE -> accepted=[0], dataset FAIL
            strict_cfg = LeRobotAuditConfig(
                policy="strict",
                min_usable_episode_ratio=0.50,
                min_usable_frame_ratio=0.50,
                state_constraints=state_c,
                action_constraints=action_c,
                cpp_eval_binary=binary,
            )
            res_strict = run_lerobot_audit(dataset, config=strict_cfg)
            self.assertEqual(res_strict.accepted_episodes, (0,))
            self.assertFalse(res_strict.passed_gate)
            ep1_strict = {e.episode_index: e for e in res_strict.episodes}[1]
            self.assertEqual(ep1_strict.status, "QUARANTINE")
            self.assertIn("ACTION_RATE_SPIKE", ep1_strict.reason_codes)
            self.assertIn("EXCESSIVE_STATIC_RATIO", ep1_strict.reason_codes)

            # 3. Custom policy: only quarantine TIMESTAMP_BACKWARD -> ep0, ep1, ep2 accepted
            custom_cfg = LeRobotAuditConfig(
                policy="custom",
                blocking_reasons=("TIMESTAMP_BACKWARD",),
                min_usable_episode_ratio=0.75,
                min_usable_frame_ratio=0.70,
                state_constraints=state_c,
                action_constraints=action_c,
                cpp_eval_binary=binary,
            )
            res_custom = run_lerobot_audit(dataset, config=custom_cfg)
            self.assertEqual(res_custom.accepted_episodes, (0, 1, 2))
            self.assertTrue(res_custom.passed_gate)

    def test_all_episodes_quarantined_and_angle_wrap_no_false_spike(self):
        binary = self._require_binary()
        with tempfile.TemporaryDirectory(prefix="robo_lr_wrap_") as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "meta").mkdir()
            (tmp / "data" / "chunk-000").mkdir(parents=True)
            (tmp / "meta" / "info.json").write_text(
                json.dumps({
                    "codebase_version": "v2.1",
                    "fps": 10,
                    "chunks_size": 1000,
                    "total_episodes": 1,
                    "total_frames": 4,
                    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.jsonl",
                    "video_path": None,
                    "features": {
                        "observation.state": {"dtype": "float32", "shape": [1]},
                        "action": {"dtype": "float32", "shape": [1]},
                    },
                }),
                encoding="utf-8",
            )
            (tmp / "meta" / "episodes.jsonl").write_text(
                json.dumps({"episode_index": 0, "tasks": [], "length": 4}) + "\n", encoding="utf-8"
            )
            # Smooth continuous rotation across +pi / -pi wrap boundary (0.1 rad per 0.1s = 1.0 rad/s)
            angles = [3.05, 3.13, -3.08, -2.98]
            rows = [
                {
                    "observation.state": [a],
                    "action": [a],
                    "timestamp": i * 0.1,
                    "frame_index": i,
                    "episode_index": 0,
                    "index": i,
                    "task_index": 0,
                }
                for i, a in enumerate(angles)
            ]
            (tmp / "data" / "chunk-000" / "episode_000000.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            # With angle_wrap=True and max_abs_rate=3.0 -> NO false spike across pi/-pi!
            c_wrap = (ChannelConstraint("yaw", "rad", -3.2, 3.2, max_abs_rate=3.0, severe_abs_rate=10.0, angle_wrap=True),)
            res_ok = run_lerobot_audit(
                tmp,
                config=LeRobotAuditConfig(
                    policy="strict",
                    state_constraints=c_wrap,
                    action_constraints=c_wrap,
                    require_video_audit=False,
                    cpp_eval_binary=binary,
                ),
            )
            self.assertEqual(res_ok.accepted_episodes, (0,))
            self.assertTrue(res_ok.passed_gate)
            self.assertEqual(res_ok.episodes[0].action_spike_frames, ())

            # Missing limits under strict policy -> all episodes quarantined (usable_episode_ratio == 0)
            res_all_q = run_lerobot_audit(
                tmp,
                config=LeRobotAuditConfig(
                    policy="strict",
                    min_usable_episode_ratio=0.0,
                    min_usable_frame_ratio=0.0,
                    require_video_audit=False,
                    cpp_eval_binary=binary,
                ),
            )
            self.assertEqual(res_all_q.accepted_episodes, ())
            self.assertEqual(res_all_q.usable_episode_ratio, 0.0)
            self.assertFalse(res_all_q.passed_gate, "zero accepted episodes must never pass dataset gate")
            self.assertIn("MISSING_LIMITS", res_all_q.episodes[0].reason_codes)

            # Verify PushT 2D preset shape and physical bounds
            ps, pa = default_pusht_2d_constraints()
            self.assertEqual(len(ps), 2)
            self.assertEqual(len(pa), 2)
            self.assertEqual((ps[0].min_limit, ps[0].max_limit), (0.0, 512.0))


if __name__ == "__main__":
    unittest.main()
