"""F03/F06/F07 state transitions, image quality and input-contract tests."""

import math
import random
import statistics
import sys
import unittest
from enum import IntEnum
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from python.qa_pipeline import (
    EpisodeSlice,
    EpisodeState as S,
    STRICT_REJECT_MASK,
    analyze_exposure,
    compute_laplacian_variance,
    detect_episode_boundaries,
    flags_to_valid_mask,
    generate_frame_quality_flags,
)


class Number(IntEnum):
    ONE = 1


class TestEpisodeBoundaries(unittest.TestCase):
    def test_state_machine_transitions_and_durations(self):
        states = [S.IDLE, S.START, S.RUNNING, S.START, S.END, S.END,
                  S.RUNNING, S.RESET, S.START, S.IDLE, S.RUNNING]
        ts = [i * 10 for i in range(len(states))]
        self.assertEqual(detect_episode_boundaries(ts, state_signals=states), [
            EpisodeSlice(0, 1, 3, 10, "next_start"),
            EpisodeSlice(1, 3, 5, 10, "state_end"),
            EpisodeSlice(2, 6, 8, 10, "state_reset"),
            EpisodeSlice(3, 8, 9, 0, "state_idle"),
            EpisodeSlice(4, 10, 11, 0, "end_of_stream"),
        ])
        self.assertEqual(detect_episode_boundaries(ts, state_signals=states,
                                                   min_episode_frames=2), [
            EpisodeSlice(0, 1, 3, 10, "next_start"),
            EpisodeSlice(1, 3, 5, 10, "state_end"),
            EpisodeSlice(2, 6, 8, 10, "state_reset"),
        ])

    def test_state_trailing_idle_trim_is_optional(self):
        ts = [0, 10, 20, 30]
        states = [S.START, S.RUNNING, S.RUNNING, S.END]
        velocities = [[1], [1], [0], [0]]
        self.assertEqual(detect_episode_boundaries(ts, states, velocities),
                         [EpisodeSlice(0, 0, 4, 30, "state_end")])
        self.assertEqual(detect_episode_boundaries(ts, states, velocities, trim_trailing_idle=True),
                         [EpisodeSlice(0, 0, 2, 10, "state_end")])
        self.assertEqual(detect_episode_boundaries(ts, states, [[0]] * 4,
                                                   trim_trailing_idle=True), [])
        self.assertEqual(detect_episode_boundaries(ts, states, trim_trailing_idle=True),
                         [EpisodeSlice(0, 0, 4, 30, "state_end")])

    def test_velocity_idle_runs_and_infinity_norm(self):
        ts = list(range(10))
        velocities = [[0, 0], [0.01, -0.01], [1, 0], [0, 0], [0, 1],
                      [0, 0], [0, 0], [0, 1], [0, 0], [0, 0]]
        self.assertEqual(detect_episode_boundaries(ts, joint_velocities=velocities,
                                                   min_idle_frames=2), [
            EpisodeSlice(0, 2, 5, 2, "velocity_idle"),
            EpisodeSlice(1, 7, 8, 0, "velocity_idle"),
        ])
        self.assertEqual(detect_episode_boundaries(ts[:9], joint_velocities=velocities[:9],
                                                   min_idle_frames=2), [
            EpisodeSlice(0, 2, 5, 2, "velocity_idle"),
            EpisodeSlice(1, 7, 8, 0, "end_of_stream"),
        ])
        self.assertEqual(detect_episode_boundaries([0, 1], joint_velocities=[[0.01, -0.01]] * 2), [])
        self.assertEqual(detect_episode_boundaries([0, 1], joint_velocities=[[1e308], [-1e308]]),
                         [EpisodeSlice(0, 0, 2, 1, "end_of_stream")])

    def test_input_validation_even_for_empty_or_unused_inputs(self):
        self.assertEqual(detect_episode_boundaries([], state_signals=[]), [])
        self.assertEqual(detect_episode_boundaries([], joint_velocities=[]), [])
        invalid = [
            lambda: detect_episode_boundaries([]),
            lambda: detect_episode_boundaries([1, 0], [S.IDLE, S.IDLE]),
            lambda: detect_episode_boundaries([True], [S.IDLE]),
            lambda: detect_episode_boundaries([Number.ONE], [S.IDLE]),
            lambda: detect_episode_boundaries("", []),
            lambda: detect_episode_boundaries([0], []),
            lambda: detect_episode_boundaries([0], ["START"]),
            lambda: detect_episode_boundaries([0], [S.START], [[]]),
            lambda: detect_episode_boundaries([0, 1], joint_velocities=[[1], [1, 2]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[[math.nan]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[[math.inf]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[[True]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[[Number.ONE]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[[10**10000]]),
            lambda: detect_episode_boundaries([0], joint_velocities=[{1}]),
            lambda: detect_episode_boundaries([], [], idle_velocity_threshold=math.inf),
            lambda: detect_episode_boundaries([], [], idle_velocity_threshold=-1),
            lambda: detect_episode_boundaries([], [], min_episode_frames=True),
            lambda: detect_episode_boundaries([], [], min_idle_frames=0),
            lambda: detect_episode_boundaries([], [], trim_trailing_idle=1),
        ]
        for i, call in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(ValueError):
                call()


class TestImageQuality(unittest.TestCase):
    def test_image_reports_feed_frame_quality_flags(self):
        images = [
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
            [[128] * 4 for _ in range(3)],
            [[255] * 4 for _ in range(3)],
        ]
        blur = [compute_laplacian_variance(image, blur_threshold=1).is_blurry for image in images]
        exposure = [analyze_exposure(image, min_mean_intensity=0, max_dark_ratio=1,
                                     max_mean_intensity=230).is_bad_exposure for image in images]
        flags = generate_frame_quality_flags(
            len(images), source_qualities=["RAW"] * len(images),
            blurry_indices=[i for i, bad in enumerate(blur) if bad],
            bad_exposure_indices=[i for i, bad in enumerate(exposure) if bad],
        )
        self.assertEqual(flags_to_valid_mask(flags, STRICT_REJECT_MASK, require_unique_source=True),
                         [True, False, False])

    def test_laplacian_against_exact_reference(self):
        rng = random.Random(60307)
        for _ in range(30):
            image = [[rng.uniform(-1000, 1000) for _ in range(7)] for _ in range(6)]
            x = [[Fraction.from_float(v) for v in row] for row in image]
            responses = [x[r-1][c] + x[r+1][c] + x[r][c-1] + x[r][c+1] - 4*x[r][c]
                         for r in range(1, 5) for c in range(1, 6)]
            expected = float(statistics.pvariance(responses))
            actual = compute_laplacian_variance(image).laplacian_variance
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-14))

    def test_laplacian_population_variance_and_threshold(self):
        image = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
        report = compute_laplacian_variance(image, blur_threshold=6.25)
        self.assertEqual(report.laplacian_variance, 6.25)
        self.assertFalse(report.is_blurry)
        self.assertTrue(compute_laplacian_variance(image, 6.26).is_blurry)
        self.assertEqual(compute_laplacian_variance([[1e308] * 4 for _ in range(4)]).laplacian_variance, 0)
        self.assertFalse(compute_laplacian_variance([[1] * 3 for _ in range(3)], 0).is_blurry)
        # Intermediate responses can exceed float range while their variance is zero.
        self.assertEqual(compute_laplacian_variance([[1e308] * 3 for _ in range(3)]).laplacian_variance, 0)
        # A common large Laplacian must not erase a small response difference.
        shifted = [[0, 1e100, 1e100, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
        self.assertEqual(compute_laplacian_variance(shifted).laplacian_variance, 0.25)
        with self.assertRaises(OverflowError):
            compute_laplacian_variance([[0, 0, 0, 0], [0, 1e308, 0, 0], [0, 0, 0, 0]])

    def test_exposure_inclusive_pixels_and_strict_limits(self):
        report = analyze_exposure([[15, 240], [15, 240]])
        self.assertEqual(report.mean_intensity, 127.5)
        self.assertEqual(report.dark_pixel_ratio, 0.5)
        self.assertEqual(report.bright_pixel_ratio, 0.5)
        self.assertFalse(report.is_bad_exposure)
        both = analyze_exposure([[0, 255]], max_dark_ratio=0.4, max_bright_ratio=0.4)
        self.assertTrue(both.is_underexposed and both.is_overexposed and both.is_bad_exposure)
        self.assertTrue(analyze_exposure([[20]]).is_underexposed)
        self.assertTrue(analyze_exposure([[231]]).is_overexposed)
        self.assertFalse(analyze_exposure([[25]], max_dark_ratio=1).is_underexposed)
        self.assertFalse(analyze_exposure([[230]], max_bright_ratio=1).is_overexposed)

    def test_extreme_finite_exposure_mean(self):
        m = sys.float_info.max
        self.assertEqual(analyze_exposure([[m, m]]).mean_intensity, m)
        self.assertEqual(analyze_exposure([[m, m, -m, -m, 1]]).mean_intensity, 0.2)

    def test_image_and_threshold_validation(self):
        invalid_images = [[], [[]], [[1], [1, 2]], "123", ["123"], [{1, 2}],
                          [[True]], [[Number.ONE]], [[math.nan]], [[math.inf]], [[10**10000]]]
        for i, image in enumerate(invalid_images):
            for fn in (analyze_exposure, compute_laplacian_variance):
                with self.subTest(case=i, function=fn.__name__), self.assertRaises(ValueError):
                    fn(image)
        for image in ([[1, 2], [3, 4]], [[1, 2, 3]] * 2, [[1, 2]] * 3):
            with self.assertRaises(ValueError):
                compute_laplacian_variance(image)
        for threshold in (-1, math.nan, math.inf, True, Number.ONE, 10**10000):
            with self.assertRaises(ValueError):
                compute_laplacian_variance([[0] * 3] * 3, threshold)
        bad_options = [
            {"dark_pixel_threshold": -1}, {"dark_pixel_threshold": 240},
            {"bright_pixel_threshold": math.inf}, {"max_dark_ratio": 1.01},
            {"max_bright_ratio": True}, {"min_mean_intensity": -1},
            {"min_mean_intensity": 231}, {"max_mean_intensity": 10**10000},
        ]
        for i, options in enumerate(bad_options):
            with self.subTest(case=i), self.assertRaises(ValueError):
                analyze_exposure([[128]], **options)

    def test_f06_exact_threshold_and_subnormal_underflow_regressions(self):
        # 复现用例：精确方差为 178900.6875，等于阈值时不应判模糊
        image = [
            [101, 103, 169, 4],
            [42, 68, 8, 43],
            [254, 101, 215, 35],
            [203, 98, 47, 74],
        ]
        rep_eq = compute_laplacian_variance(image, blur_threshold=178900.6875)
        self.assertEqual(rep_eq.laplacian_variance, 178900.6875)
        self.assertFalse(rep_eq.is_blurry)

        rep_gt = compute_laplacian_variance(
            image, blur_threshold=math.nextafter(178900.6875, math.inf)
        )
        self.assertTrue(rep_gt.is_blurry)

        # 极小方差（精确值 4e-400 > 0，float64 下溢为 0.0）与极小阈值比较
        tiny = [
            [0.0, 1e-200, 0.0, 0.0],
            [1e-200, 0.0, 1e-200, 0.0],
            [0.0, 1e-200, 0.0, 0.0],
        ]
        rep_tiny_zero = compute_laplacian_variance(tiny, blur_threshold=0.0)
        self.assertFalse(rep_tiny_zero.is_blurry)
        rep_tiny_sub = compute_laplacian_variance(
            tiny, blur_threshold=math.nextafter(0.0, 1.0)
        )
        self.assertTrue(rep_tiny_sub.is_blurry)

    def test_f07_constant_and_near_threshold_exact_mean_regressions(self):
        # 常量图像（0.1 / 0.7）均值必须精确等于像素值，不误判过曝或欠曝
        for val in (0.1, 0.7):
            rep = analyze_exposure(
                [[val, val, val]],
                min_mean_intensity=val,
                max_mean_intensity=val,
                max_dark_ratio=1.0,
            )
            self.assertEqual(rep.mean_intensity, val)
            self.assertFalse(rep.is_underexposed)
            self.assertFalse(rep.is_overexposed)
            self.assertFalse(rep.is_bad_exposure)

        # 非恒定近边界图像：精确均值严格越界，即使 float 均值舍入回阈值也必须准确判出
        a = 1.0
        b_up = math.nextafter(a, 2.0)
        rep_over = analyze_exposure(
            [[a, a, b_up]],
            dark_pixel_threshold=0.0,
            bright_pixel_threshold=10.0,
            min_mean_intensity=a,
            max_mean_intensity=a,
        )
        self.assertTrue(rep_over.is_overexposed)
        self.assertFalse(rep_over.is_underexposed)
        self.assertTrue(rep_over.is_bad_exposure)

        b_down = math.nextafter(a, 0.0)
        rep_under = analyze_exposure(
            [[a, a, b_down]],
            dark_pixel_threshold=0.0,
            bright_pixel_threshold=10.0,
            min_mean_intensity=a,
            max_mean_intensity=a,
        )
        self.assertTrue(rep_under.is_underexposed)
        self.assertFalse(rep_under.is_overexposed)
        self.assertTrue(rep_under.is_bad_exposure)


if __name__ == "__main__":
    unittest.main()
