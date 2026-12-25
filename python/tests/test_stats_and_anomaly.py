"""Unit tests for E01-E11 statistics, anomaly detection (T09), and smoothing filters.

Compatible with both `pytest` and `python3 -m unittest`.
"""

import math
import os
import random
import sys
import unittest
from fractions import Fraction

# Allow running directly from repository root without editable install
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from python.qa_pipeline.stats_and_anomaly import (  # noqa: E402
    check_numeric_validity,
    check_physical_range,
    compare_anomaly_detectors,
    compute_basic_stats,
    detect_anomalies_iqr,
    detect_anomalies_mad,
    detect_anomalies_zscore,
    detect_rate_of_change,
    ema_filter,
    evaluate_anomaly_detector,
    estimate_step_response_lag,
    moving_average_filter,
    percentile,
)


class TestBasicStatsAndValidity(unittest.TestCase):
    def test_e08_numeric_validity(self):
        data = [1.0, math.nan, 2.5, math.inf, -math.inf, 3.0]
        report = check_numeric_validity(data)
        self.assertEqual(report.total_count, 6)
        self.assertEqual(report.valid_count, 3)
        self.assertEqual(report.nan_indices, [1])
        self.assertEqual(report.inf_indices, [3, 4])
        self.assertEqual(report.invalid_indices, [1, 3, 4])
        self.assertAlmostEqual(report.valid_ratio, 0.5)
        self.assertFalse(report.is_all_valid)

        empty_report = check_numeric_validity([])
        self.assertTrue(empty_report.is_all_valid)
        self.assertAlmostEqual(empty_report.valid_ratio, 1.0)

    def test_e01_e02_e03_basic_stats_and_percentiles(self):
        # 0..100 linear sequence (101 points) -> exact P50=50, P95=95, P99=99
        seq = [float(i) for i in range(101)]
        stats = compute_basic_stats(seq)
        self.assertEqual(stats.count, 101)
        self.assertAlmostEqual(stats.mean, 50.0)
        self.assertAlmostEqual(stats.median, 50.0)
        self.assertAlmostEqual(stats.p50, 50.0)
        self.assertAlmostEqual(stats.p95, 95.0)
        self.assertAlmostEqual(stats.p99, 99.0)
        self.assertAlmostEqual(stats.min_val, 0.0)
        self.assertAlmostEqual(stats.max_val, 100.0)
        # Population variance of 0..100 is (101^2 - 1)/12 = 850.0
        self.assertAlmostEqual(stats.variance, 850.0)
        self.assertAlmostEqual(stats.std, math.sqrt(850.0))

        # Sample variance (ddof=1) and ignoring NaN/Inf
        noisy = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0, math.nan, math.inf]
        s_pop = compute_basic_stats(noisy, ddof=0)
        self.assertEqual(s_pop.count, 8)
        self.assertAlmostEqual(s_pop.mean, 5.0)
        self.assertAlmostEqual(s_pop.variance, 4.0)
        self.assertAlmostEqual(s_pop.std, 2.0)

        s_sample = compute_basic_stats(noisy, ddof=1)
        self.assertAlmostEqual(s_sample.variance, 32.0 / 7.0)

        with self.assertRaises(ValueError):
            compute_basic_stats([math.nan, math.inf])
        with self.assertRaises(ValueError):
            percentile([1.0, 2.0], 105.0)

    def test_e07_physical_range(self):
        # Joint angle limits [-3.14, 3.14]
        angles = [-3.5, -3.14, 0.0, 3.14, 3.2, math.nan]
        rep_inc = check_physical_range(angles, min_limit=-3.14, max_limit=3.14, inclusive=True)
        self.assertEqual(rep_inc.below_min_indices, [0])
        self.assertEqual(rep_inc.above_max_indices, [4])
        self.assertEqual(rep_inc.non_finite_indices, [5])
        self.assertEqual(rep_inc.violation_indices, [0, 4, 5])
        self.assertFalse(rep_inc.is_within_range)
        self.assertAlmostEqual(rep_inc.violation_rate, 0.5)

        rep_exc = check_physical_range([-3.14, 0.0, 3.14], min_limit=-3.14, max_limit=3.14, inclusive=False)
        self.assertEqual(rep_exc.violation_indices, [0, 2])

        with self.assertRaises(ValueError):
            check_physical_range([0.0], min_limit=5.0, max_limit=1.0)

    def test_e09_rate_of_change(self):
        ts = [0.0, 0.01, 0.02, 0.03, 0.04]
        vals = [0.0, 0.1, 0.2, 2.5, 2.6]  # index 3 jumps by +2.3 in 0.01s => rate = 230/s
        rep = detect_rate_of_change(vals, timestamps_s=ts, max_abs_diff=1.0, max_abs_rate=50.0)
        self.assertEqual(len(rep.first_diffs), 4)
        self.assertAlmostEqual(rep.first_diffs[2], 2.3)
        self.assertAlmostEqual(rep.rates[2], 230.0)
        self.assertEqual(rep.jump_indices, [3])

        with self.assertRaises(ValueError):
            detect_rate_of_change([1.0, 2.0], timestamps_s=[0.0])


class TestAnomalyDetectionAndFiltering(unittest.TestCase):
    def test_review_regressions(self):
        for invalid in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                check_physical_range([1.0], max_limit=invalid)
            for detector in (detect_anomalies_zscore, detect_anomalies_mad):
                with self.assertRaises(ValueError):
                    detector([1.0], threshold=invalid)
            with self.assertRaises(ValueError):
                detect_anomalies_iqr([1.0], k=invalid)
            with self.assertRaises(ValueError):
                detect_rate_of_change([0, 1], [0, invalid], max_abs_rate=1)
            with self.assertRaises(ValueError):
                estimate_step_response_lag([0, 1], 0, 0, invalid)
        for times in ([1, 1], [2, 1]):
            with self.assertRaises(ValueError):
                detect_rate_of_change([0, 100], times, max_abs_rate=1)
        with self.assertRaises(ValueError):
            evaluate_anomaly_detector("test", 2, [5], [5])
        self.assertEqual(evaluate_anomaly_detector("test", 2, [], []).f1_score, 0.0)
        self.assertEqual(compute_basic_stats([1e308, 1e308]).mean, 1e308)
        with self.assertRaises(OverflowError):
            compute_basic_stats([-1e308, 1e308])
        result = moving_average_filter([math.nan, 1e16, 1, 1, math.inf, math.nan], 2)
        for invalid_window in (1.5, math.nan, 0):
            with self.assertRaises(ValueError):
                moving_average_filter([1, 2], invalid_window)
        self.assertTrue(math.isnan(result[0]) and math.isnan(result[-1]))
        self.assertAlmostEqual(result[3], 1.0)
        self.assertEqual(moving_average_filter([1e308, 1e308, -1e308], 2), [1e308, 1e308, 0.0])
        with self.assertRaises(ValueError):
            estimate_step_response_lag([1], 0, 1, 1)
        self.assertEqual(estimate_step_response_lag([10, 6, 4, 0], 0, 10, 0), 2)
        self.assertEqual(estimate_step_response_lag([-1e308, 0.0], 0, -1e308, 1e308), 1)

    def test_t09_masking_effect_on_spikes(self):
        """Extreme spike masking: Z-score can miss secondary spikes while MAD/IQR remain robust."""
        rng = random.Random(2026)
        n = 100
        signal = [rng.gauss(0.0, 0.1) for _ in range(n)]
        # Inject one moderate spike (+1.5) and one extreme outlier (+80.0)
        signal[20] = 1.5
        signal[60] = 80.0
        gt = [20, 60]

        evals = compare_anomaly_detectors(signal, gt, zscore_threshold=3.0, iqr_k=1.5, mad_threshold=3.5)
        # Z-score std is inflated by +80.0 (~8.0), so +1.5 has Z < 0.3 and is missed (FNR = 0.5)!
        self.assertEqual(evals["zscore"].tp, 1)
        self.assertEqual(evals["zscore"].fn, 1)
        self.assertAlmostEqual(evals["zscore"].false_negative_rate, 0.5)

        # MAD and IQR resist masking and detect both spikes
        self.assertEqual(evals["mad"].detection_rate, 1.0)
        self.assertEqual(evals["iqr"].detection_rate, 1.0)
        self.assertLess(evals["mad"].false_positive_rate, 0.05)

    def test_t09_spikes_plus_collision_step_comparison(self):
        """T09 core experiment: signal with single-point spikes + real collision step change."""
        rng = random.Random(42)
        n = 200
        # Normal baseline ~ 0.0 with small noise (±0.05)
        signal = [rng.uniform(-0.05, 0.05) for _ in range(n)]
        # Real physical collision step change during [120, 149]: sustained force +2.0
        for i in range(120, 150):
            signal[i] += 2.0
        # True single-point sensor glitches (spikes) at indices 30, 75, 175
        spike_indices = [30, 75, 175]
        signal[30] += 8.0
        signal[75] -= 7.5
        signal[175] += 9.0

        evals = compare_anomaly_detectors(signal, spike_indices, zscore_threshold=3.0, iqr_k=1.5, mad_threshold=3.5)

        # All 3 methods catch the large single-point spikes
        for name, ev in evals.items():
            self.assertEqual(ev.detection_rate, 1.0, f"{name} should detect all 3 large spikes")
            self.assertEqual(ev.false_negative_rate, 0.0, f"{name} should have 0 FNR on large spikes")

        # Crucial quantitative insight: on a 15% sustained step change (+2.0),
        # global Z-score has lower FPR on the step (inflated std), while global IQR/MAD
        # flag the entire 30-sample step plateau as false positives if spikes are the only GT!
        self.assertLess(evals["zscore"].false_positive_rate, evals["mad"].false_positive_rate)
        self.assertGreater(evals["iqr"].fp, 0)
        self.assertGreater(evals["mad"].fp, 0)

        # Edge case: constant signal (zero variance / zero MAD / zero IQR) never divides by zero
        const_sig = [5.0] * 10
        self.assertEqual(detect_anomalies_zscore(const_sig).anomaly_indices, [])
        self.assertEqual(detect_anomalies_iqr(const_sig).anomaly_indices, [])
        self.assertEqual(detect_anomalies_mad(const_sig).anomaly_indices, [])

    def test_e10_e11_smoothing_and_phase_lag(self):
        # Step signal: 0.0 for [0..19], 10.0 for [20..59]
        step_sig = [0.0] * 20 + [10.0] * 40

        ma_fast = moving_average_filter(step_sig, window_size=5)
        ma_slow = moving_average_filter(step_sig, window_size=15)
        lag_ma_fast = estimate_step_response_lag(ma_fast, step_index=20, low_level=0.0, high_level=10.0)
        lag_ma_slow = estimate_step_response_lag(ma_slow, step_index=20, low_level=0.0, high_level=10.0)
        self.assertIsNotNone(lag_ma_fast)
        self.assertIsNotNone(lag_ma_slow)
        self.assertLess(lag_ma_fast, lag_ma_slow)  # larger window -> larger phase lag

        ema_fast = ema_filter(step_sig, alpha=0.5)
        ema_slow = ema_filter(step_sig, alpha=0.1)
        lag_ema_fast = estimate_step_response_lag(ema_fast, step_index=20, low_level=0.0, high_level=10.0)
        lag_ema_slow = estimate_step_response_lag(ema_slow, step_index=20, low_level=0.0, high_level=10.0)
        self.assertIsNotNone(lag_ema_fast)
        self.assertIsNotNone(lag_ema_slow)
        self.assertLess(lag_ema_fast, lag_ema_slow)  # smaller alpha -> larger phase lag

        # Verify noise variance reduction on noisy signal
        rng = random.Random(7)
        noisy = [rng.gauss(0.0, 1.0) for _ in range(200)]
        raw_std = compute_basic_stats(noisy).std
        ma_std = compute_basic_stats(moving_average_filter(noisy, 9)).std
        ema_std = compute_basic_stats(ema_filter(noisy, 0.2)).std
        self.assertLess(ma_std, raw_std)
        self.assertLess(ema_std, raw_std)

        # Invalid parameters
        with self.assertRaises(ValueError):
            moving_average_filter(step_sig, window_size=0)
        with self.assertRaises(ValueError):
            ema_filter(step_sig, alpha=0.0)
        with self.assertRaises(ValueError):
            ema_filter(step_sig, alpha=1.5)

    def test_v041_numeric_stability_and_type_checks(self):
        # 1. Z-score / IQR / MAD scaled computation avoids overflow at +/-1e308
        extreme = [-1e308, -1e308, -1e308, -1e308, -1e308, 1e308]
        z_res = detect_anomalies_zscore(extreme, threshold=2.0)
        iqr_res = detect_anomalies_iqr(extreme, k=1.5)
        mad_res = detect_anomalies_mad(extreme, threshold=3.5)
        self.assertEqual(z_res.anomaly_indices, [5])
        self.assertEqual(iqr_res.anomaly_indices, [5])
        self.assertEqual(mad_res.anomaly_indices, [5])
        self.assertEqual(detect_anomalies_zscore([1e308, 1e308]).anomaly_indices, [])

        # 2. E09 scaled rate avoids false jump when diff overflows to inf
        roc = detect_rate_of_change([-1e308, 1e308], timestamps_s=[0.0, 1e308], max_abs_rate=3.0)
        self.assertAlmostEqual(roc.rates[0], 2.0)
        self.assertEqual(roc.jump_indices, [])

        # 3. Strict integer checks reject bool and float
        with self.assertRaises(ValueError):
            compute_basic_stats([1.0, 2.0, 3.0], ddof=True)
        with self.assertRaises(ValueError):
            evaluate_anomaly_detector("zscore", True, [], [])
        with self.assertRaises(ValueError):
            evaluate_anomaly_detector("zscore", 3, [True], [])
        with self.assertRaises(ValueError):
            evaluate_anomaly_detector("zscore", 3, [], [False])
        with self.assertRaises(ValueError):
            moving_average_filter([1.0, 2.0], window_size=True)
        with self.assertRaises(ValueError):
            estimate_step_response_lag([0.0, 10.0], step_index=True, low_level=0.0, high_level=10.0)

        # 4. compare_anomaly_detectors evaluates strictly over finite samples (NaN/Inf do not dilute FPR)
        base = [0.0] * 10 + [10.0] + [math.nan] * 50
        evals = compare_anomaly_detectors(base, [10])
        self.assertEqual(evals["zscore"].tp + evals["zscore"].fp + evals["zscore"].fn + evals["zscore"].tn, 11)
        self.assertEqual(evals["zscore"].tn, 10)
        with self.assertRaises(ValueError):
            compare_anomaly_detectors(base, [11])  # points to NaN

    def test_v042_near_constant_underflow_and_cross_scale_precision(self):
        # 1. E04 Z-score on near-constant sequence [1.0, 1.0, nextafter(1.0, 2.0)]
        near_const = [1.0, 1.0, math.nextafter(1.0, 2.0)]
        z_nc = detect_anomalies_zscore(near_const, threshold=1.2)
        self.assertEqual(z_nc.anomaly_indices, [2])
        self.assertAlmostEqual(z_nc.scores[0], math.sqrt(0.5), places=12)
        self.assertAlmostEqual(z_nc.scores[1], math.sqrt(0.5), places=12)
        self.assertAlmostEqual(z_nc.scores[2], math.sqrt(2.0), places=12)

        # 2. E01 tiny variance underflow does not zero out std (strict relative error check)
        tiny_stats = compute_basic_stats([0.0, 1e-200])
        self.assertGreater(tiny_stats.mean, 0.0)
        self.assertGreater(tiny_stats.std, 0.0)
        self.assertTrue(math.isclose(tiny_stats.mean, 5e-201, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(tiny_stats.std, 5e-201, rel_tol=1e-12, abs_tol=0.0))
        self.assertEqual(tiny_stats.variance, 0.0)  # 2.5e-401 underflows float64

        # 3. E05/E06 cross-scale [0.0, 1e-200, 2e-200, 1e-200, 1e308] preserves small cluster spread
        cross = [0.0, 1e-200, 2e-200, 1e-200, 1e308]
        iqr_cross = detect_anomalies_iqr(cross, k=1.5)
        mad_cross = detect_anomalies_mad(cross, threshold=3.5)
        self.assertEqual(iqr_cross.anomaly_indices, [4])
        self.assertEqual(mad_cross.anomaly_indices, [4])

        # 4. E11 EMA preserves subnormal constant [5e-324, 5e-324]
        subnormal = math.nextafter(0.0, 1.0)
        self.assertEqual(ema_filter([subnormal, subnormal], 0.5), [subnormal, subnormal])

    def test_v043_iqr_mad_threshold_overflow_and_step_lag_rounding(self):
        # 1. E05 IQR: k * iqr > DBL_MAX must not overflow lower fence to -inf and miss outlier
        iqr_seq = [-1.7e308, 1e308, 1e308, 1.7e308, 1.7e308]
        iqr_hit = detect_anomalies_iqr(iqr_seq, k=3.0)
        self.assertEqual(iqr_hit.anomaly_indices, [0])
        self.assertTrue(math.isclose(iqr_hit.scores[0], 27.0 / 7.0, rel_tol=1e-12, abs_tol=0.0))
        self.assertEqual(detect_anomalies_iqr(iqr_seq, k=4.0).anomaly_indices, [])

        # 2. E06 MAD: dev / mad > DBL_MAX when k_consistency * dev / mad <= DBL_MAX must not false-positive
        mad_seq = [-0.5, -0.5, 0.0, 0.5, 0.5, 1e308]
        mad_below = detect_anomalies_mad(mad_seq, threshold=1.5e308)
        self.assertEqual(mad_below.anomaly_indices, [])
        self.assertTrue(math.isfinite(mad_below.scores[5]))
        self.assertTrue(
            math.isclose(mad_below.scores[5], (0.6744897501960817 * 2.0) * 1.0e308, rel_tol=1e-12, abs_tol=0.0)
        )
        mad_above = detect_anomalies_mad(mad_seq, threshold=1.3e308)
        self.assertEqual(mad_above.anomaly_indices, [5])

        # Subnormal MAD ratio preserves exact k_consistency score without underflowing k * dev
        sub = math.nextafter(0.0, 1.0)
        mad_sub = detect_anomalies_mad([0.0, sub, 2.0 * sub], threshold=3.5)
        self.assertEqual(mad_sub.anomaly_indices, [])
        self.assertTrue(math.isclose(mad_sub.scores[0], 0.6744897501960817, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(mad_sub.scores[2], 0.6744897501960817, rel_tol=1e-12, abs_tol=0.0))

        # 3. E11 step lag: 1-ULP step must not round target back to low_level and falsely return 0
        high_1ulp = math.nextafter(1.0, 2.0)
        self.assertEqual(estimate_step_response_lag([1.0, high_1ulp], 0, 1.0, high_1ulp), 1)
        self.assertEqual(estimate_step_response_lag([high_1ulp, 1.0], 0, high_1ulp, 1.0), 1)

        high_2ulp = math.nextafter(high_1ulp, 2.0)
        self.assertEqual(estimate_step_response_lag([1.0, high_1ulp, high_2ulp], 0, 1.0, high_2ulp, 0.5), 1)
        self.assertEqual(estimate_step_response_lag([1.0, high_1ulp, high_2ulp], 0, 1.0, high_2ulp, 0.75), 2)

        # Full float64 span step lag without overflow
        self.assertEqual(
            estimate_step_response_lag([-1.7e308, -0.1e308, 0.0, 1.7e308], 0, -1.7e308, 1.7e308, 0.5),
            2,
        )

    def test_v044_exact_iqr_mad_ema_and_step_lag_t01_to_t12(self):
        a = 1.0
        b = math.nextafter(a, 2.0)
        s = math.nextafter(0.0, 1.0)

        # T01: [a, a, b, b], MAD threshold=1.0 -> no anomalies, all scores == 0.67448975...
        mad_t01 = detect_anomalies_mad([a, a, b, b], threshold=1.0)
        self.assertEqual(mad_t01.anomaly_indices, [])
        for sc in mad_t01.scores:
            self.assertTrue(math.isclose(sc, 0.6744897501960817, rel_tol=1e-12, abs_tol=0.0))

        # T02: [a, b, b, b], IQR k=4.0 -> no anomalies, score at idx 0 == 3.0; k=2.9 -> [0]
        iqr_t02 = detect_anomalies_iqr([a, b, b, b], k=4.0)
        self.assertEqual(iqr_t02.anomaly_indices, [])
        self.assertEqual(detect_anomalies_iqr([a, b, b, b], k=2.9).anomaly_indices, [0])
        self.assertTrue(math.isclose(detect_anomalies_iqr([a, b, b, b], k=2.9).scores[0], 3.0, rel_tol=1e-12))

        # T03: [0, 5e-324], MAD threshold=1.0 -> no anomalies, scores == 0.67448975...
        mad_t03 = detect_anomalies_mad([0.0, s], threshold=1.0)
        self.assertEqual(mad_t03.anomaly_indices, [])
        self.assertTrue(math.isclose(mad_t03.scores[0], 0.6744897501960817, rel_tol=1e-12))
        self.assertTrue(math.isclose(mad_t03.scores[1], 0.6744897501960817, rel_tol=1e-12))

        # T04: +/-1e308 mixed input matches exact Fraction reference
        mixed_ext = [-1e308, -1.0, 0.0, 1.0, 1e308]
        self.assertEqual(detect_anomalies_iqr(mixed_ext, k=1.5).anomaly_indices, [0, 4])
        self.assertEqual(detect_anomalies_mad(mixed_ext, threshold=3.5).anomaly_indices, [0, 4])

        # T05 & T06: zero IQR and zero MAD degenerate rules
        iqr_zero = detect_anomalies_iqr([5.0, 5.0, 5.0, 5.0, 5.0001], k=1.5)
        self.assertEqual(iqr_zero.anomaly_indices, [4])
        self.assertTrue(math.isinf(iqr_zero.scores[4]))
        mad_zero = detect_anomalies_mad([5.0, 5.0, 5.0, 5.0001], threshold=3.5)
        self.assertEqual(mad_zero.anomaly_indices, [3])
        self.assertTrue(math.isinf(mad_zero.scores[3]))

        # T07 & T08: EMA exact mode on [s, 2*s] (1.5*s -> 2*s) and normal-magnitude single rounding
        self.assertEqual(ema_filter([s, 2.0 * s], 0.5, exact=True), [s, 2.0 * s])
        seq_t08 = [1.0, 1.0 + 3.0 * math.ulp(1.0), 2.0]
        ema_ex = ema_filter(seq_t08, 0.3, exact=True)
        ref_state = seq_t08[0]
        a_ex = Fraction.from_float(0.3)
        for idx, x in enumerate(seq_t08):
            if idx > 0:
                ref_state = float(a_ex * Fraction.from_float(x) + (1 - a_ex) * Fraction.from_float(ref_state))
            self.assertEqual(ema_ex[idx], ref_state)

        # T09 & T10: exact step progress == fraction hits, 1-ULP below fraction misses
        # Span = 2.0 (1.0 -> 3.0), fraction = 0.25 -> exact target 1.5
        self.assertEqual(estimate_step_response_lag([1.0, 1.5, 3.0], 0, 1.0, 3.0, 0.25), 1)
        below_target = math.nextafter(1.5, 1.0)
        self.assertEqual(estimate_step_response_lag([1.0, below_target, 3.0], 0, 1.0, 3.0, 0.25), 2)

        # T11: NaN / Inf mixed in retains invalid semantics
        with_nan = [a, math.nan, a, b, math.inf, b]
        mad_nan = detect_anomalies_mad(with_nan, threshold=1.0)
        self.assertEqual(mad_nan.anomaly_indices, [])
        self.assertTrue(math.isnan(mad_nan.scores[1]) and math.isnan(mad_nan.scores[4]))
        iqr_nan = detect_anomalies_iqr([a, math.nan, b, b, b], k=4.0)
        self.assertEqual(iqr_nan.anomaly_indices, [])
        self.assertTrue(math.isnan(iqr_nan.scores[1]))

        # T12: Randomized cross-check against naive Fraction oracle (including near-threshold & ties)
        def ref_percentile_frac(sorted_f, num, den):
            n = len(sorted_f)
            lo, rem = divmod((n - 1) * num, den)
            hi = min(lo + 1, n - 1)
            return ((den - rem) * sorted_f[lo] + rem * sorted_f[hi]) / den

        rng = random.Random(20261225)
        for _ in range(40):
            base = rng.choice([0.0, 1.0, -1e100, s])
            step = math.ulp(base) if base != 0.0 else s
            sample = [base + rng.randint(-3, 3) * step for _ in range(rng.randint(4, 15))]
            sample.append(base + 20 * step)
            k_val = 1.5
            t_val = 1.0

            # Exact Fraction IQR reference
            sf = sorted(Fraction.from_float(x) for x in sample)
            q1f = ref_percentile_frac(sf, 1, 4)
            q3f = ref_percentile_frac(sf, 3, 4)
            iqrf = q3f - q1f
            kf = Fraction.from_float(k_val)
            exp_iqr = [
                idx for idx, x in enumerate(sample)
                if (Fraction.from_float(x) < q1f and (iqrf == 0 or (q1f - Fraction.from_float(x)) > kf * iqrf))
                or (Fraction.from_float(x) > q3f and (iqrf == 0 or (Fraction.from_float(x) - q3f) > kf * iqrf))
            ]
            self.assertEqual(detect_anomalies_iqr(sample, k=k_val).anomaly_indices, exp_iqr)

            # Exact Fraction MAD reference
            medf = ref_percentile_frac(sf, 1, 2)
            devsf = sorted(abs(xf - medf) for xf in sf)
            madf = ref_percentile_frac(devsf, 1, 2)
            cf = Fraction.from_float(0.6744897501960817)
            tf = Fraction.from_float(t_val)
            exp_mad = [
                idx for idx, x in enumerate(sample)
                if (madf == 0 and Fraction.from_float(x) != medf)
                or (madf > 0 and cf * abs(Fraction.from_float(x) - medf) > tf * madf)
            ]
            self.assertEqual(detect_anomalies_mad(sample, threshold=t_val).anomaly_indices, exp_mad)

    def test_v045_e04_exact_integer_zscore_and_permutation_invariance(self):
        a = 1.0
        b = math.nextafter(a, 2.0)
        s = math.nextafter(0.0, 1.0)

        # 1. Integer threshold boundary: [3, 0, -3, -1, -1, 2], threshold=1 -> [0, 2]
        res_int = detect_anomalies_zscore([3, 0, -3, -1, -1, 2], threshold=1.0)
        self.assertEqual(res_int.anomaly_indices, [0, 2])

        # 2. Constant sequence -> no anomalies, all scores 0.0
        res_const = detect_anomalies_zscore([5, 5, 5], threshold=1.0)
        self.assertEqual(res_const.anomaly_indices, [])
        self.assertEqual(res_const.scores, [0.0, 0.0, 0.0])

        # 3. Adjacent floats [a, a, nextafter(a, 2.0)]
        res_adj = detect_anomalies_zscore([a, a, b], threshold=1.2)
        self.assertEqual(res_adj.anomaly_indices, [2])
        self.assertTrue(math.isclose(res_adj.scores[0], math.sqrt(0.5), rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(res_adj.scores[2], math.sqrt(2.0), rel_tol=1e-12, abs_tol=0.0))

        # 4. Subnormal [0, 5e-324], threshold=1 -> no anomalies (exact z = 1.0)
        res_sub = detect_anomalies_zscore([0.0, s], threshold=1.0)
        self.assertEqual(res_sub.anomaly_indices, [])
        self.assertTrue(math.isclose(res_sub.scores[0], 1.0, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(res_sub.scores[1], 1.0, rel_tol=1e-12, abs_tol=0.0))

        # 5. Extreme span [-1e308, 1e308], threshold=1 -> no anomalies (exact z = 1.0)
        res_ext = detect_anomalies_zscore([-1e308, 1e308], threshold=1.0)
        self.assertEqual(res_ext.anomaly_indices, [])
        self.assertTrue(math.isclose(res_ext.scores[0], 1.0, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(res_ext.scores[1], 1.0, rel_tol=1e-12, abs_tol=0.0))

        # 6. Non-finite values preserve original indices and NaN scores
        res_nf = detect_anomalies_zscore([0.0, math.nan, 2.0, math.inf], threshold=0.5)
        self.assertEqual(res_nf.anomaly_indices, [0, 2])
        self.assertTrue(math.isnan(res_nf.scores[1]) and math.isnan(res_nf.scores[3]))

        # 6b. P3 score underflow guard: [1.0, -1.0, 1e-200, 0.0], threshold=1e-201
        res_u = detect_anomalies_zscore([1.0, -1.0, 1e-200, 0.0], threshold=1e-201)
        self.assertEqual(res_u.anomaly_indices, [0, 1, 2, 3])
        self.assertGreater(res_u.scores[3], 0.0)
        expected_s3 = (1e-200 / 4.0) / math.sqrt(0.5)
        self.assertTrue(math.isclose(res_u.scores[3], expected_s3, rel_tol=1e-12, abs_tol=0.0))
        self.assertTrue(math.isclose(res_u.scores[2], 3.0 * expected_s3, rel_tol=1e-12, abs_tol=0.0))

        # 7. Randomized cross-check against Fraction oracle + permutation invariance
        rng = random.Random(20260405)
        for _ in range(40):
            base = rng.choice([0.0, 1.0, -1e100, 1e200, s])
            step = math.ulp(base) if base != 0.0 else s
            sample = [base + rng.randint(-4, 4) * step for _ in range(rng.randint(3, 16))]
            if rng.random() < 0.3:
                sample.append(base + 15 * step)
            threshold = rng.choice([0.5, 1.0, 1.5, 2.0, 3.0])

            fracs = [Fraction.from_float(x) for x in sample]
            n = len(fracs)
            mean_f = sum(fracs) / n
            var_f = sum((xf - mean_f) ** 2 for xf in fracs) / n
            t_sq = Fraction.from_float(threshold) ** 2
            expected = [
                idx for idx, xf in enumerate(fracs)
                if var_f > 0 and (xf - mean_f) ** 2 > t_sq * var_f
            ]
            actual = detect_anomalies_zscore(sample, threshold=threshold).anomaly_indices
            self.assertEqual(actual, expected)

            # Permutation invariance: shuffling must preserve per-item classification
            indexed = list(enumerate(sample))
            rng.shuffle(indexed)
            perm_vals = [x for _, x in indexed]
            perm_res = detect_anomalies_zscore(perm_vals, threshold=threshold)
            mapped_back = sorted(indexed[p_idx][0] for p_idx in perm_res.anomaly_indices)
            self.assertEqual(mapped_back, actual)


if __name__ == "__main__":
    unittest.main()
