"""Unit tests for F01-F05 valid segment extraction, completeness, and quality flags,
plus P1 (F03/F06/F07) reserved interface stubs.

Compatible with both `pytest` and `python3 -m unittest`.
"""

import math
import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from python.qa_pipeline import (  # noqa: E402
    ALL_KNOWN_QUALITY_MASK,
    FATAL_QUALITY_MASK,
    SOURCE_QUALITY_MASK,
    STRICT_REJECT_MASK,
    EpisodeSlice,
    EpisodeState,
    FrameQualityFlag,
    ImageBlurReport,
    ImageExposureReport,
    MissingSegment,
    ModalityCompleteness,
    MultimodalCompletenessReport,
    ValidSegment,
    analyze_exposure,
    check_numeric_validity,
    check_physical_range,
    compute_laplacian_variance,
    compute_multimodal_completeness,
    detect_anomalies_mad,
    detect_episode_boundaries,
    detect_missing_segments,
    extract_valid_segments,
    flags_to_valid_mask,
    generate_frame_quality_flags,
    parse_frame_quality_flag,
    parse_frame_quality_flags,
)


class TestEpisodeBuilder(unittest.TestCase):
    # ==========================================
    # F05: 逐帧质量标签与掩码投影
    # ==========================================
    def test_f05_source_qualities_and_bitmask_composition(self):
        flags = generate_frame_quality_flags(
            total_frames=6,
            source_qualities=["RAW", "INTERPOLATED", "ZOH", "INVALID_GAP", "RAW", "RAW"],
            outlier_indices=[1, 4],
            non_finite_indices=[2],
            blurry_indices=[4],
            bad_exposure_indices=[5],
        )
        self.assertEqual(flags[0], FrameQualityFlag.RAW)
        self.assertEqual(flags[1], FrameQualityFlag.INTERPOLATED | FrameQualityFlag.OUTLIER)
        self.assertEqual(flags[2], FrameQualityFlag.ZOH | FrameQualityFlag.NON_FINITE)
        # INVALID_GAP 必须自动叠加 MISSING
        self.assertEqual(flags[3], FrameQualityFlag.MISSING)
        self.assertEqual(
            flags[4],
            FrameQualityFlag.RAW | FrameQualityFlag.OUTLIER | FrameQualityFlag.BLURRY,
        )
        self.assertEqual(flags[5], FrameQualityFlag.RAW | FrameQualityFlag.BAD_EXPOSURE)

        # FATAL_QUALITY_MASK 仅剔除 MISSING / NON_FINITE
        fatal_mask = flags_to_valid_mask(flags, reject_mask=FATAL_QUALITY_MASK)
        self.assertEqual(fatal_mask, [True, True, False, False, True, True])

        # STRICT_REJECT_MASK 同时剔除 OUTLIER / BLURRY / BAD_EXPOSURE
        strict_mask = flags_to_valid_mask(flags, reject_mask=STRICT_REJECT_MASK)
        self.assertEqual(strict_mask, [True, False, False, False, False, False])

    def test_f05_validation_errors(self):
        # 未知 source_qualities 值必须抛 ValueError
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(2, source_qualities=["RAW", "UNKNOWN"])
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(2, source_qualities=["raw", "RAW"])
        # 长度不匹配
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(3, source_qualities=["RAW", "RAW"])
        # 负帧数或 bool 帧数
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(-1)
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(True)
        # 越界索引或 bool 索引
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(3, outlier_indices=[3])
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(3, missing_indices=[-1])
        with self.assertRaises(ValueError):
            generate_frame_quality_flags(3, blurry_indices=[True])
        # 非 FrameQualityFlag 输入
        with self.assertRaises(ValueError):
            flags_to_valid_mask([0, 1])  # type: ignore[list-item]

    # ==========================================
    # F02: 连续缺失区间检测与硬切断判定
    # ==========================================
    def test_f02_interior_neighbor_span_and_boundary_degradation(self):
        # 100Hz 采样（10ms = 10_000_000 ns 间隔），共 10 帧：0ms..90ms
        # 索引 0: 首部单帧缺失 -> 段内跨度 0ms
        # 索引 3: 中间单帧缺失 -> 邻帧跨度 ts[4]-ts[2] = 40ms - 20ms = 20ms
        # 索引 6..7: 中间两帧缺失 -> 邻帧跨度 ts[8]-ts[5] = 80ms - 50ms = 30ms
        # 索引 9: 尾部单帧缺失 -> 段内跨度 0ms
        ts = [i * 10_000_000 for i in range(10)]
        mask = [False, True, True, False, True, True, False, False, True, False]

        segs = detect_missing_segments(mask, timestamps_ns=ts, max_gap_ns=20_000_000)
        self.assertEqual(len(segs), 4)

        self.assertEqual(
            segs[0],
            MissingSegment(start_idx=0, end_idx=1, frame_count=1, duration_ns=0, is_hard_cut=False),
        )
        # 精确等于阈值 20ms -> 不触发硬切断（> max_gap_ns 才触发）
        self.assertEqual(
            segs[1],
            MissingSegment(
                start_idx=3, end_idx=4, frame_count=1, duration_ns=20_000_000, is_hard_cut=False
            ),
        )
        # 30ms > 20ms -> 硬切断
        self.assertEqual(
            segs[2],
            MissingSegment(
                start_idx=6, end_idx=8, frame_count=2, duration_ns=30_000_000, is_hard_cut=True
            ),
        )
        self.assertEqual(
            segs[3],
            MissingSegment(start_idx=9, end_idx=10, frame_count=1, duration_ns=0, is_hard_cut=False),
        )

    def test_f02_leading_trailing_multi_frame_and_exact_threshold(self):
        # 首部 3 帧缺失（0ms..20ms -> 段内跨度 20ms），尾部 2 帧缺失（50ms..60ms -> 段内跨度 10ms）
        ts = [0, 10, 20, 30, 40, 50, 60]
        mask = [False, False, False, True, True, False, False]

        segs_eq = detect_missing_segments(mask, timestamps_ns=ts, max_gap_ns=20, max_gap_frames=3)
        self.assertEqual(segs_eq[0].duration_ns, 20)
        self.assertFalse(segs_eq[0].is_hard_cut)
        self.assertEqual(segs_eq[1].duration_ns, 10)
        self.assertFalse(segs_eq[1].is_hard_cut)

        # max_gap_ns = 19 时，首部 20ns > 19ns 触发硬切断
        segs_gt_time = detect_missing_segments(mask, timestamps_ns=ts, max_gap_ns=19)
        self.assertTrue(segs_gt_time[0].is_hard_cut)
        self.assertFalse(segs_gt_time[1].is_hard_cut)

        # max_gap_frames = 2 时，首部 3 帧 > 2 帧触发硬切断
        segs_gt_frames = detect_missing_segments(mask, max_gap_frames=2)
        self.assertIsNone(segs_gt_frames[0].duration_ns)
        self.assertTrue(segs_gt_frames[0].is_hard_cut)
        self.assertFalse(segs_gt_frames[1].is_hard_cut)

    def test_f02_all_valid_all_invalid_and_errors(self):
        self.assertEqual(detect_missing_segments([]), [])
        self.assertEqual(detect_missing_segments([True, True, True]), [])
        all_bad = detect_missing_segments([False, False, False], timestamps_ns=[10, 20, 35])
        self.assertEqual(
            all_bad,
            [MissingSegment(start_idx=0, end_idx=3, frame_count=3, duration_ns=25, is_hard_cut=False)],
        )

        # 非法参数校验
        with self.assertRaises(ValueError):
            detect_missing_segments([True, False], max_gap_ns=10)  # 缺少 timestamps_ns
        with self.assertRaises(ValueError):
            detect_missing_segments([True, False], timestamps_ns=[20, 10])  # 时间戳回退
        with self.assertRaises(ValueError):
            detect_missing_segments([True, False], timestamps_ns=[10])  # 长度不匹配
        with self.assertRaises(ValueError):
            detect_missing_segments([1, 0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            detect_missing_segments([True, False], timestamps_ns=[0, True])  # bool 时间戳

    # ==========================================
    # F01: 连续有效区间提取与碎片过滤
    # ==========================================
    def test_f01_strict_mode_and_fragment_filtering(self):
        # 10ms 步长：有效段 [0,1)(1帧,0ms), [2,5)(3帧,20ms), [6,10)(4帧,30ms)
        ts = [i * 10_000_000 for i in range(10)]
        mask = [True, False, True, True, True, False, True, True, True, True]

        all_segs = extract_valid_segments(mask, timestamps_ns=ts)
        self.assertEqual(
            all_segs,
            [
                ValidSegment(0, 1, 1, 1, 0, 0),
                ValidSegment(2, 5, 3, 3, 0, 20_000_000),
                ValidSegment(6, 10, 4, 4, 0, 30_000_000),
            ],
        )

        # 过滤短碎片：至少 3 帧且持续 >= 25ms -> 仅保留 [6, 10)
        filtered = extract_valid_segments(
            mask, timestamps_ns=ts, min_frames=3, min_duration_ns=25_000_000
        )
        self.assertEqual(filtered, [ValidSegment(6, 10, 4, 4, 0, 30_000_000)])

    def test_f01_bridge_short_gaps_and_trim_boundaries(self):
        # 100Hz (10ms 间隔)，14 帧：
        # 0: False (首部缺失 -> 必须裁剪)
        # 1..2: True
        # 3: False (中间 1 帧缺失 -> 邻帧跨度 20ms <= 30ms -> 允许桥接)
        # 4..5: True
        # 6..9: False (中间 4 帧缺失 -> 邻帧跨度 50ms > 30ms -> 硬切断)
        # 10..12: True
        # 13: False (尾部缺失 -> 必须裁剪)
        ts = [i * 10_000_000 for i in range(14)]
        mask = [
            False,
            True, True,
            False,
            True, True,
            False, False, False, False,
            True, True, True,
            False,
        ]

        segs = extract_valid_segments(
            mask,
            timestamps_ns=ts,
            max_gap_ns=30_000_000,
            bridge_short_gaps=True,
        )
        self.assertEqual(
            segs,
            [
                # [1, 6): 5 帧，其中 4 有效、1 缺失，时长 ts[5]-ts[1] = 40ms
                ValidSegment(
                    start_idx=1,
                    end_idx=6,
                    frame_count=5,
                    valid_frame_count=4,
                    missing_frame_count=1,
                    duration_ns=40_000_000,
                ),
                # [10, 13): 3 帧，全有效，时长 ts[12]-ts[10] = 20ms
                ValidSegment(
                    start_idx=10,
                    end_idx=13,
                    frame_count=3,
                    valid_frame_count=3,
                    missing_frame_count=0,
                    duration_ns=20_000_000,
                ),
            ],
        )

    def test_f01_validation_errors(self):
        with self.assertRaises(ValueError):
            extract_valid_segments([True], min_frames=0)
        with self.assertRaises(ValueError):
            extract_valid_segments([True], min_frames=True)
        with self.assertRaises(ValueError):
            extract_valid_segments([True], min_duration_ns=10)  # 缺少 timestamps_ns
        with self.assertRaises(ValueError):
            extract_valid_segments([True], timestamps_ns=[0], min_duration_ns=-1)
        with self.assertRaises(ValueError):
            extract_valid_segments([True], bridge_short_gaps=1)  # type: ignore[arg-type]

    # ==========================================
    # F04: 多模态完整率计算与准入门槛判定
    # ==========================================
    def test_f04_five_modality_completeness_and_gate(self):
        # 5 模态各 10 帧
        masks = {
            "camera":      [True, True, True, True, True, True, True, True, False, True],  # 0.9
            "imu":         [True] * 10,                                                     # 1.0
            "joint_state": [True, True, False, True, True, True, True, True, True, True],  # 0.9
            "pose":        [True, True, True, True, False, True, True, True, True, True],  # 0.9
            "action":      [True, True, True, True, True, True, True, True, True, False],  # 0.9
        }
        # 联合有效帧：剔除索引 2, 4, 8, 9 -> 6/10 = 0.6
        report = compute_multimodal_completeness(
            masks,
            min_modality_completeness=0.85,
            min_joint_completeness=0.6,
        )
        self.assertIsInstance(report, MultimodalCompletenessReport)
        self.assertEqual(report.total_frames, 10)
        self.assertAlmostEqual(report.modalities["camera"].completeness_rate, 0.9)
        self.assertAlmostEqual(report.modalities["imu"].completeness_rate, 1.0)
        self.assertEqual(report.joint_valid_frames, 6)
        self.assertEqual(report.joint_missing_frames, 4)
        self.assertAlmostEqual(report.joint_completeness_rate, 0.6)
        self.assertTrue(report.passed_gate)
        self.assertEqual(report.failed_modalities, [])

        # 提高门槛：单模态 0.95 -> 4 个模态不达标；联合 0.8 -> 整体不通过
        strict_report = compute_multimodal_completeness(
            masks,
            min_modality_completeness=0.95,
            min_joint_completeness=0.8,
        )
        self.assertFalse(strict_report.passed_gate)
        self.assertEqual(
            strict_report.failed_modalities,
            ["camera", "joint_state", "pose", "action"],
        )

    def test_f04_empty_and_invalid_inputs(self):
        # 空序列（0 帧）在正门槛下应拒绝通过，防止空数据误过检
        empty_report = compute_multimodal_completeness(
            {"camera": [], "imu": []},
            min_modality_completeness=0.9,
            min_joint_completeness=0.9,
        )
        self.assertEqual(empty_report.total_frames, 0)
        self.assertEqual(empty_report.joint_completeness_rate, 0.0)
        self.assertFalse(empty_report.passed_gate)
        self.assertEqual(empty_report.failed_modalities, ["camera", "imu"])

        with self.assertRaises(ValueError):
            compute_multimodal_completeness({})
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"": [True]})
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True, False], "imu": [True]})
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True]}, min_modality_completeness=math.nan)
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True]}, min_joint_completeness=1.1)
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True]}, min_joint_completeness=-0.01)

    # ==========================================
    # Phase 4 (E06/E07/E08) + Phase 5 (F05/F04/F02/F01) 端到端闭环
    # ==========================================
    def test_end_to_end_qa_to_episode_segments_pipeline(self):
        # 模拟 30Hz (33ms 步长) 20 帧机械臂轨迹，含 NaN、单点尖峰毛刺、超限位、连续重采样断流
        step_ns = 33_000_000
        ts = [i * step_ns for i in range(20)]
        joint_pos = [
            0.0, 0.02, 0.04, 0.06, 0.08,
            math.nan,  # 5: 非有限值
            0.12, 0.14, 0.16, 0.18,
            0.20, 0.22, 0.24, 0.26,  # 10..13: 相机断流 4 帧（邻帧跨度 165ms > 100ms）
            0.28, 0.30, 5.0,  # 16: 尖峰异常 & 超关节限位 [-2.0, 2.0]
            0.34, 0.36, 0.38,
        ]

        # Phase 4 质检
        num_rep = check_numeric_validity(joint_pos)
        range_rep = check_physical_range(joint_pos, min_limit=-2.0, max_limit=2.0)
        mad_rep = detect_anomalies_mad(joint_pos, threshold=3.5)

        self.assertEqual(num_rep.invalid_indices, [5])
        self.assertIn(16, range_rep.above_max_indices)
        self.assertIn(16, mad_rep.anomaly_indices)

        # F05 逐帧质量标签
        joint_flags = generate_frame_quality_flags(
            total_frames=20,
            source_qualities=["RAW"] * 20,
            non_finite_indices=num_rep.invalid_indices,
            outlier_indices=sorted(set(range_rep.violation_indices) | set(mad_rep.anomaly_indices)),
        )
        cam_qualities = ["RAW"] * 10 + ["INVALID_GAP"] * 4 + ["RAW"] * 6
        cam_flags = generate_frame_quality_flags(total_frames=20, source_qualities=cam_qualities)

        # F04 多模态完整率
        comp = compute_multimodal_completeness(
            {
                "joint_state": flags_to_valid_mask(joint_flags, reject_mask=STRICT_REJECT_MASK),
                "camera": flags_to_valid_mask(cam_flags, reject_mask=FATAL_QUALITY_MASK),
            },
            min_modality_completeness=0.75,
            min_joint_completeness=0.65,
        )
        self.assertTrue(comp.passed_gate)
        # 联合失效帧为 5, 10, 11, 12, 13, 16 -> 14/20 = 0.70
        self.assertEqual(comp.joint_valid_frames, 14)
        self.assertAlmostEqual(comp.joint_completeness_rate, 0.70)

        # F02 缺失区间检测（硬切断阈值 100ms）
        gaps = detect_missing_segments(comp.joint_valid_mask, timestamps_ns=ts, max_gap_ns=100_000_000)
        self.assertEqual(len(gaps), 3)
        # 索引 5（邻帧跨度 66ms <= 100ms -> 软缺口）
        self.assertFalse(gaps[0].is_hard_cut)
        self.assertEqual(gaps[0].duration_ns, 66_000_000)
        # 索引 10..13（邻帧跨度 165ms > 100ms -> 硬切断）
        self.assertTrue(gaps[1].is_hard_cut)
        self.assertEqual(gaps[1].duration_ns, 165_000_000)
        # 索引 16（邻帧跨度 66ms <= 100ms -> 软缺口）
        self.assertFalse(gaps[2].is_hard_cut)

        # F01 桥接短缺口，仅在 >100ms 处硬切断，且要求有效帧数 >= 5
        segs = extract_valid_segments(
            comp.joint_valid_mask,
            timestamps_ns=ts,
            max_gap_ns=100_000_000,
            min_frames=5,
            bridge_short_gaps=True,
        )
        self.assertEqual(len(segs), 2)
        # 第一段 [0, 10): 10 帧（9 有效 + 1 缺失），时长 9 * 33ms = 297ms
        self.assertEqual(segs[0], ValidSegment(0, 10, 10, 9, 1, 297_000_000))
        # 第二段 [14, 20): 6 帧（5 有效 + 1 缺失），时长 5 * 33ms = 165ms
        self.assertEqual(segs[1], ValidSegment(14, 20, 6, 5, 1, 165_000_000))

    # ==========================================
    # P1 预留数据结构与占位接口校验（F03 / F06 / F07）
    # ==========================================
    def test_p1_reserved_types_and_stubs(self):
        self.assertEqual(EpisodeState.START.value, "START")
        ep = EpisodeSlice(0, 0, 100, 1_000_000_000, "state_machine")
        self.assertEqual(ep.episode_id, 0)

        blur = ImageBlurReport(laplacian_variance=120.5, is_blurry=False, threshold=100.0)
        self.assertFalse(blur.is_blurry)

        exp = ImageExposureReport(
            mean_intensity=128.0,
            dark_pixel_ratio=0.02,
            bright_pixel_ratio=0.01,
            is_underexposed=False,
            is_overexposed=False,
            is_bad_exposure=False,
        )
        self.assertFalse(exp.is_bad_exposure)

        with self.assertRaises(NotImplementedError):
            detect_episode_boundaries([0, 10])
        with self.assertRaises(NotImplementedError):
            compute_laplacian_variance([[0.0, 0.0], [0.0, 0.0]])
        with self.assertRaises(NotImplementedError):
            analyze_exposure([[128.0]])

    # ==========================================
    # v0.5.1 代码评审回归测试
    # ==========================================
    def test_v051_review_regressions(self):
        # 1. [P2] F04 空数据在默认门槛（None）及零门槛（0.0）下均不得通过准入
        empty_default = compute_multimodal_completeness({"camera": [], "imu": []})
        self.assertEqual(empty_default.total_frames, 0)
        self.assertFalse(empty_default.passed_gate)

        empty_zero_thr = compute_multimodal_completeness(
            {"camera": [], "imu": []},
            min_modality_completeness=0.0,
            min_joint_completeness=0.0,
        )
        self.assertFalse(empty_zero_thr.passed_gate)

        # 2. [P2] F01 启用 bridge_short_gaps=True 必须提供 max_gap_ns 或 max_gap_frames
        with self.assertRaises(ValueError):
            extract_valid_segments([True] + [False] * 1000 + [True], bridge_short_gaps=True)
        with self.assertRaises(ValueError):
            extract_valid_segments([], bridge_short_gaps=True)
        # 提供 max_gap_frames 后正常切段
        split_segs = extract_valid_segments(
            [True] + [False] * 10 + [True],
            max_gap_frames=3,
            bridge_short_gaps=True,
        )
        self.assertEqual(
            split_segs,
            [
                ValidSegment(0, 1, 1, 1, 0, None),
                ValidSegment(11, 12, 1, 1, 0, None),
            ],
        )

        # 3. [P3] F05 flags_to_valid_mask 拒绝未知质量位
        with self.assertRaises(ValueError):
            flags_to_valid_mask([FrameQualityFlag(256)], STRICT_REJECT_MASK)
        with self.assertRaises(ValueError):
            flags_to_valid_mask(
                [FrameQualityFlag.RAW | FrameQualityFlag(1 << 9)], FATAL_QUALITY_MASK
            )
        with self.assertRaises(ValueError):
            flags_to_valid_mask([FrameQualityFlag(511)], FATAL_QUALITY_MASK)
        with self.assertRaises(ValueError):
            flags_to_valid_mask([FrameQualityFlag.RAW], FrameQualityFlag(256))
        with self.assertRaises(ValueError):
            flags_to_valid_mask([FrameQualityFlag.RAW], FrameQualityFlag.MISSING | FrameQualityFlag(1 << 10))

        # 合法已知位与补集掩码（~RAW 仅保留已定义位）应正常工作
        self.assertEqual(
            flags_to_valid_mask(
                [FrameQualityFlag.NONE, FrameQualityFlag.RAW, FrameQualityFlag.INTERPOLATED],
                reject_mask=~FrameQualityFlag.RAW,
            ),
            [True, True, False],
        )
        self.assertEqual(
            flags_to_valid_mask([FrameQualityFlag.NONE], reject_mask=ALL_KNOWN_QUALITY_MASK),
            [True],
        )

    # ==========================================
    # v0.5.2 复审回归测试
    # ==========================================
    def test_v052_review_regressions(self):
        # 1. [P2] F04 零联合有效帧时不得通过准入门槛（即使各单模态达标）
        disjoint = compute_multimodal_completeness(
            {"camera": [True, False], "imu": [False, True]},
            min_modality_completeness=0.5,
        )
        self.assertEqual(disjoint.total_frames, 2)
        self.assertEqual(disjoint.joint_valid_frames, 0)
        self.assertEqual(disjoint.joint_completeness_rate, 0.0)
        self.assertEqual(disjoint.failed_modalities, [])
        self.assertFalse(disjoint.passed_gate)

        # 即便显式传入 0.0 门槛，零联合有效帧也必须拒入
        disjoint_zero_thr = compute_multimodal_completeness(
            {"camera": [True, False], "imu": [False, True]},
            min_modality_completeness=0.0,
            min_joint_completeness=0.0,
        )
        self.assertFalse(disjoint_zero_thr.passed_gate)

        # 2. [P3] F04 极大/极小整数阈值必须统一抛出 ValueError（而非 OverflowError）
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True]}, min_joint_completeness=10**400)
        with self.assertRaises(ValueError):
            compute_multimodal_completeness({"camera": [True]}, min_modality_completeness=-(10**400))
        # 合法整数边界 0 与 1 应正常通过校验
        exact_int_gate = compute_multimodal_completeness(
            {"camera": [True]}, min_modality_completeness=1, min_joint_completeness=1
        )
        self.assertTrue(exact_int_gate.passed_gate)

        # 3. F05 require_source=True 显式来源校验策略
        self.assertEqual(
            SOURCE_QUALITY_MASK,
            FrameQualityFlag.RAW | FrameQualityFlag.INTERPOLATED | FrameQualityFlag.ZOH,
        )
        sample_flags = [
            FrameQualityFlag.NONE,
            FrameQualityFlag.RAW,
            FrameQualityFlag.INTERPOLATED,
            FrameQualityFlag.ZOH,
            FrameQualityFlag.RAW | FrameQualityFlag.OUTLIER,
        ]
        # 默认 require_source=False：保持向后兼容，NONE 视为无缺陷
        self.assertEqual(
            flags_to_valid_mask(sample_flags, reject_mask=STRICT_REJECT_MASK),
            [True, True, True, True, False],
        )
        # require_source=True：拒绝未标注来源的 NONE 帧
        self.assertEqual(
            flags_to_valid_mask(
                sample_flags, reject_mask=STRICT_REJECT_MASK, require_source=True
            ),
            [False, True, True, True, False],
        )
        with self.assertRaises(ValueError):
            flags_to_valid_mask(sample_flags, require_source=1)  # type: ignore[arg-type]

    # ==========================================
    # v0.5.3 对抗式容器/枚举/极值边界测试
    # ==========================================
    def test_v053_adversarial_boundary_checks(self):
        # 1. 非有序序列（str/bytes/memoryview/set/dict/非映射）与 Enum 伪装整数均应统一抛 ValueError
        bad_calls = [
            lambda: generate_frame_quality_flags(0, source_qualities=""),  # type: ignore[arg-type]
            lambda: generate_frame_quality_flags(3, missing_indices={0: "x"}),  # type: ignore[arg-type]
            lambda: generate_frame_quality_flags(3, outlier_indices={0, 1}),  # type: ignore[arg-type]
            lambda: generate_frame_quality_flags(FrameQualityFlag.RAW),
            lambda: flags_to_valid_mask(""),  # type: ignore[arg-type]
            lambda: flags_to_valid_mask(b""),  # type: ignore[arg-type]
            lambda: flags_to_valid_mask(memoryview(b"")),  # type: ignore[arg-type]
            lambda: flags_to_valid_mask({FrameQualityFlag.RAW}),  # type: ignore[arg-type]
            lambda: detect_missing_segments({True: 1, False: 2}),  # type: ignore[arg-type]
            lambda: detect_missing_segments({True, False}),  # type: ignore[arg-type]
            lambda: detect_missing_segments(""),  # type: ignore[arg-type]
            lambda: detect_missing_segments([True, False, True], max_gap_frames=FrameQualityFlag.RAW),
            lambda: extract_valid_segments(""),  # type: ignore[arg-type]
            lambda: extract_valid_segments([True, False], timestamps_ns={0: "a", 10: "b"}),  # type: ignore[arg-type]
            lambda: extract_valid_segments([True], min_frames=FrameQualityFlag.RAW),
            lambda: compute_multimodal_completeness(["camera"]),  # type: ignore[arg-type]
            lambda: compute_multimodal_completeness({"   ": [True]}),
            lambda: compute_multimodal_completeness({"cam": {True: 1}}),  # type: ignore[arg-type]
            lambda: compute_multimodal_completeness({"cam": ""}),  # type: ignore[arg-type]
            lambda: compute_multimodal_completeness(
                {"cam": [True]}, min_joint_completeness=FrameQualityFlag.RAW
            ),
            lambda: compute_multimodal_completeness(
                {"cam": [True]}, min_modality_completeness=math.nextafter(1.0, 2.0)
            ),
            lambda: compute_multimodal_completeness(
                {"cam": [True]}, min_joint_completeness=-math.nextafter(0.0, 1.0)
            ),
        ]
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call()

        # 2. 合法只读序列（tuple / range）与 -0.0 门槛应正常工作
        flags_from_tuple = generate_frame_quality_flags(
            total_frames=2,
            source_qualities=("RAW", "ZOH"),
            outlier_indices=range(1, 2),
        )
        self.assertEqual(
            flags_from_tuple,
            [FrameQualityFlag.RAW, FrameQualityFlag.ZOH | FrameQualityFlag.OUTLIER],
        )
        neg_zero_rep = compute_multimodal_completeness(
            {"camera": (True, False)}, min_modality_completeness=-0.0, min_joint_completeness=-0.0
        )
        self.assertTrue(neg_zero_rep.passed_gate)

        # 3. 极值 int64 时间戳跨度无溢出（INT64_MIN .. INT64_MAX）
        int64_min = -(1 << 63)
        int64_max = (1 << 63) - 1
        full_span = int64_max - int64_min  # (1 << 64) - 1
        extreme_ts = [int64_min, 0, int64_max]
        extreme_mask = [True, False, True]

        segs_eq = detect_missing_segments(extreme_mask, timestamps_ns=extreme_ts, max_gap_ns=full_span)
        self.assertEqual(len(segs_eq), 1)
        self.assertEqual(segs_eq[0].duration_ns, full_span)
        self.assertFalse(segs_eq[0].is_hard_cut)

        segs_gt = detect_missing_segments(
            extreme_mask, timestamps_ns=extreme_ts, max_gap_ns=full_span - 1
        )
        self.assertTrue(segs_gt[0].is_hard_cut)

        bridged_extreme = extract_valid_segments(
            extreme_mask, timestamps_ns=extreme_ts, max_gap_ns=full_span, bridge_short_gaps=True
        )
        self.assertEqual(bridged_extreme, [ValidSegment(0, 3, 3, 2, 1, full_span)])

        # 4. 重复时间戳 + 0ns 跨度 + max_gap_frames=0 边界
        dup_ts = [100, 100, 100, 100]
        dup_mask = [True, False, True, True]
        self.assertEqual(
            extract_valid_segments(
                dup_mask, timestamps_ns=dup_ts, max_gap_ns=0, bridge_short_gaps=True
            ),
            [ValidSegment(0, 4, 4, 3, 1, 0)],
        )
        self.assertEqual(
            extract_valid_segments(
                dup_mask, timestamps_ns=dup_ts, max_gap_frames=0, bridge_short_gaps=True
            ),
            [ValidSegment(0, 1, 1, 1, 0, 0), ValidSegment(2, 4, 2, 2, 0, 0)],
        )
        self.assertEqual(
            extract_valid_segments(dup_mask, timestamps_ns=dup_ts, min_duration_ns=1), []
        )

        # 5. F01 双阈值（max_gap_ns 与 max_gap_frames）OR 硬切断语义 & 全无效/孤立单帧裁剪
        ts6 = [0, 10, 20, 30, 40, 50]
        mask6 = [True, False, False, True, False, True]
        # Gap1=[1,3) (2帧,30ns), Gap2=[4,5) (1帧,20ns)
        # 仅按帧数硬切断 Gap1
        self.assertEqual(
            extract_valid_segments(
                mask6, timestamps_ns=ts6, max_gap_ns=100, max_gap_frames=1, bridge_short_gaps=True
            ),
            [ValidSegment(0, 1, 1, 1, 0, 0), ValidSegment(3, 6, 3, 2, 1, 20)],
        )
        # 仅按时间硬切断 Gap1
        self.assertEqual(
            extract_valid_segments(
                mask6, timestamps_ns=ts6, max_gap_ns=25, max_gap_frames=10, bridge_short_gaps=True
            ),
            [ValidSegment(0, 1, 1, 1, 0, 0), ValidSegment(3, 6, 3, 2, 1, 20)],
        )
        # 全无效序列在桥接模式下返回空列表
        self.assertEqual(
            extract_valid_segments([False, False, False], max_gap_frames=5, bridge_short_gaps=True),
            [],
        )
        # 单帧有效夹在首尾硬切断之间
        self.assertEqual(
            extract_valid_segments(
                [False, False, True, False, False], max_gap_frames=1, bridge_short_gaps=True
            ),
            [ValidSegment(2, 3, 1, 1, 0, None)],
        )

        # 6. F04 输出隔离性：后续修改调用方输入列表不影响已返回报告
        cam_list = [True, True]
        rep = compute_multimodal_completeness({"camera": cam_list})
        cam_list[0] = False
        self.assertEqual(rep.joint_valid_mask, [True, True])

    # ==========================================
    # v0.5.4: F05 来源唯一性 / 原始整数解析 / F04 必需模态校验
    # ==========================================
    def test_v054_f05_require_unique_source(self):
        flags = [
            FrameQualityFlag.NONE,                                                      # 0 个来源位
            FrameQualityFlag.RAW,                                                       # 1 个来源位
            FrameQualityFlag.INTERPOLATED,                                              # 1 个来源位
            FrameQualityFlag.ZOH,                                                       # 1 个来源位
            FrameQualityFlag.RAW | FrameQualityFlag.ZOH,                                # 2 个来源位
            FrameQualityFlag.RAW | FrameQualityFlag.INTERPOLATED | FrameQualityFlag.ZOH,# 3 个来源位
            FrameQualityFlag.RAW | FrameQualityFlag.OUTLIER,                            # 1 个来源位 + 异常
        ]

        # 两个参数均为 False：仅按拒绝掩码过滤
        self.assertEqual(
            flags_to_valid_mask(flags, STRICT_REJECT_MASK),
            [True, True, True, True, True, True, False],
        )
        # require_source=True, require_unique_source=False：0 拒，1 和 >=2 继续检查拒绝掩码
        self.assertEqual(
            flags_to_valid_mask(flags, STRICT_REJECT_MASK, require_source=True),
            [False, True, True, True, True, True, False],
        )
        # require_unique_source=True：0 和 >=2 均拒，1 继续检查拒绝掩码
        self.assertEqual(
            flags_to_valid_mask(flags, STRICT_REJECT_MASK, require_unique_source=True),
            [False, True, True, True, False, False, False],
        )
        # 唯一来源 + OUTLIER 在 FATAL_QUALITY_MASK 下通过，在 STRICT_REJECT_MASK 下拒绝
        self.assertEqual(
            flags_to_valid_mask(
                [FrameQualityFlag.RAW | FrameQualityFlag.OUTLIER],
                FATAL_QUALITY_MASK,
                require_unique_source=True,
            ),
            [True],
        )
        # 两者均为 True：按来源位恰好为 1 判断
        self.assertEqual(
            flags_to_valid_mask(
                flags,
                STRICT_REJECT_MASK,
                require_source=True,
                require_unique_source=True,
            ),
            [False, True, True, True, False, False, False],
        )
        # require_unique_source 非 bool -> ValueError
        with self.assertRaises(ValueError):
            flags_to_valid_mask(flags, require_unique_source=1)  # type: ignore[arg-type]
        # 多来源且含未知质量位：先校验未知位，必须抛 ValueError
        with self.assertRaises(ValueError):
            flags_to_valid_mask(
                [FrameQualityFlag.RAW | FrameQualityFlag.ZOH | FrameQualityFlag(256)],
                STRICT_REJECT_MASK,
                require_unique_source=True,
            )
        # 255 可由 parse_frame_quality_flag 解析，但在 require_unique_source=True 下判 False
        all_bits = parse_frame_quality_flag(255)
        self.assertEqual(
            flags_to_valid_mask(
                [all_bits], reject_mask=FrameQualityFlag.NONE, require_unique_source=True
            ),
            [False],
        )

    def test_v054_f05_parse_raw_quality_flags(self):
        # 单点与批量合法解析（0, 1, 255）
        self.assertEqual(parse_frame_quality_flag(0), FrameQualityFlag.NONE)
        self.assertEqual(parse_frame_quality_flag(1), FrameQualityFlag.RAW)
        self.assertEqual(parse_frame_quality_flag(255), ALL_KNOWN_QUALITY_MASK)
        self.assertEqual(
            parse_frame_quality_flags([0, 1, 255]),
            [FrameQualityFlag.NONE, FrameQualityFlag.RAW, ALL_KNOWN_QUALITY_MASK],
        )

        # 自定义 int 子类、bool、Enum、负数（-255/-1）、未知位（256/511）及超大整数（10**10000）均抛 ValueError
        class CustomInt(int):
            pass

        invalid_raws = [
            -255,
            -1,
            256,
            511,
            10**10000,
            -(10**10000),
            True,
            False,
            FrameQualityFlag.RAW,
            1.0,
            "1",
            CustomInt(1),
        ]
        for bad in invalid_raws:
            with self.assertRaises(ValueError) as ctx:
                parse_frame_quality_flag(bad)  # type: ignore[arg-type]
            # 确认异常消息不含 int_max_str_digits 内部转换失败
            self.assertNotIn("Exceeds the limit", str(ctx.exception))

        # 批量输入中间元素非法：抛 ValueError 且错误信息包含元素下标
        with self.assertRaises(ValueError) as ctx_mid:
            parse_frame_quality_flags([0, 1, -255, 2])
        self.assertIn("[2]", str(ctx_mid.exception))

        with self.assertRaises(ValueError) as ctx_huge:
            parse_frame_quality_flags([0, 10**10000])
        self.assertIn("[1]", str(ctx_huge.exception))
        self.assertNotIn("Exceeds the limit", str(ctx_huge.exception))

        # 非有序序列批量输入抛 ValueError
        for bad_seq in ("", b"\x01", {1}, {1: "a"}):
            with self.assertRaises(ValueError):
                parse_frame_quality_flags(bad_seq)  # type: ignore[arg-type]

    def test_v054_f04_required_modalities(self):
        # 1. 仅传入 camera 但要求 camera + imu -> 缺失 imu，拒入
        rep_missing = compute_multimodal_completeness(
            {"camera": [True, True]},
            required_modalities=["camera", "imu"],
        )
        self.assertFalse(rep_missing.passed_gate)
        self.assertEqual(rep_missing.missing_required_modalities, ["imu"])
        self.assertEqual(rep_missing.failed_modalities, ["imu"])

        # 2. 必需模态重复且缺失 -> 保序去重
        rep_dup = compute_multimodal_completeness(
            {"camera": [True, True]},
            required_modalities=["imu", "pose", "imu", "camera", "pose"],
        )
        self.assertFalse(rep_dup.passed_gate)
        self.assertEqual(rep_dup.missing_required_modalities, ["imu", "pose"])
        self.assertEqual(rep_dup.failed_modalities, ["imu", "pose"])

        # 3. 已有模态完整率不达标，同时另一必需模态缺失 -> 先已有不达标，再追加缺失必需模态
        rep_both = compute_multimodal_completeness(
            {"camera": [True, False], "joint_state": [True, True]},
            min_modality_completeness=0.8,
            required_modalities=["camera", "imu", "action"],
        )
        self.assertFalse(rep_both.passed_gate)
        self.assertEqual(rep_both.missing_required_modalities, ["imu", "action"])
        self.assertEqual(rep_both.failed_modalities, ["camera", "imu", "action"])

        # 4. 精确字符串匹配：不静默 strip，避免空格名称冲突
        rep_exact = compute_multimodal_completeness(
            {"camera": [True, True]},
            required_modalities=[" camera "],
        )
        self.assertFalse(rep_exact.passed_gate)
        self.assertEqual(rep_exact.missing_required_modalities, [" camera "])

        # 5. required_modalities=[] 与 None 行为一致；必需模态齐全时通过
        rep_none = compute_multimodal_completeness({"camera": [True, True]}, required_modalities=None)
        rep_empty_req = compute_multimodal_completeness({"camera": [True, True]}, required_modalities=[])
        rep_ok = compute_multimodal_completeness(
            {"camera": [True, True], "imu": [True, True]},
            required_modalities=["camera", "imu"],
        )
        self.assertEqual(rep_none, rep_empty_req)
        self.assertTrue(rep_none.passed_gate)
        self.assertTrue(rep_ok.passed_gate)
        self.assertEqual(rep_ok.missing_required_modalities, [])

        # 6. 旧式位置参数构造 MultimodalCompletenessReport：新字段默认为独立空列表
        legacy_a = MultimodalCompletenessReport(1, {}, [True], 1, 0, 1.0, True, [])
        legacy_b = MultimodalCompletenessReport(1, {}, [True], 1, 0, 1.0, True, [])
        self.assertEqual(legacy_a.missing_required_modalities, [])
        self.assertIsNot(legacy_a.missing_required_modalities, legacy_b.missing_required_modalities)

        # 7. 非法 required_modalities 抛 ValueError
        for bad_req in ("camera", [""], ["   "], [123], {"imu"}):
            with self.assertRaises(ValueError):
                compute_multimodal_completeness(
                    {"camera": [True]}, required_modalities=bad_req  # type: ignore[arg-type]
                )

    def test_v055_error_messages_avoid_huge_int_formatting(self):
        huge = 10**10000

        # 1. 索引越界：保留字段名与元素下标，不触发 int_max_str_digits
        with self.assertRaises(ValueError) as ctx_idx:
            generate_frame_quality_flags(1, missing_indices=[huge])
        msg_idx = str(ctx_idx.exception)
        self.assertIn("missing_indices[0]", msg_idx)
        self.assertNotIn("Exceeds the limit", msg_idx)

        # 2. 时间戳回退：保留字段名与回退下标，不触发 int_max_str_digits
        with self.assertRaises(ValueError) as ctx_ts:
            detect_missing_segments([True, False], timestamps_ns=[huge, 0])
        msg_ts = str(ctx_ts.exception)
        self.assertIn("timestamps_ns", msg_ts)
        self.assertIn("index 1", msg_ts)
        self.assertNotIn("Exceeds the limit", msg_ts)

        # 3. 非法来源标签传入超大整数：保留字段名、下标与类型名，不触发 int_max_str_digits
        with self.assertRaises(ValueError) as ctx_sq:
            generate_frame_quality_flags(1, source_qualities=[huge])  # type: ignore[list-item]
        msg_sq = str(ctx_sq.exception)
        self.assertIn("source_qualities[0]", msg_sq)
        self.assertIn("int", msg_sq)
        self.assertNotIn("Exceeds the limit", msg_sq)


if __name__ == "__main__":
    unittest.main()
