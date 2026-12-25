"""Offline QA statistics, anomaly detection, and smoothing filters (E01-E11).

Pure Python standard-library implementation with zero third-party dependencies,
designed for offline robotics data inspection, cleaning, and quantitative evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set


# ==========================================
# 数据报告结构
# ==========================================
@dataclass(frozen=True)
class NumericValidityReport:
    total_count: int
    valid_count: int
    nan_indices: List[int]
    inf_indices: List[int]
    invalid_indices: List[int]
    valid_ratio: float
    is_all_valid: bool


@dataclass(frozen=True)
class BasicStatsReport:
    count: int
    mean: float
    variance: float
    std: float
    min_val: float
    max_val: float
    median: float
    p50: float
    p95: float
    p99: float


@dataclass(frozen=True)
class RangeCheckReport:
    total_count: int
    violation_indices: List[int]
    below_min_indices: List[int]
    above_max_indices: List[int]
    non_finite_indices: List[int]
    violation_rate: float
    is_within_range: bool


@dataclass(frozen=True)
class RateOfChangeReport:
    first_diffs: List[float]
    rates: List[float]
    jump_indices: List[int]


@dataclass(frozen=True)
class AnomalyDetectionResult:
    method: str
    anomaly_indices: List[int]
    scores: List[float]
    threshold: float


@dataclass(frozen=True)
class DetectorEvaluation:
    method: str
    tp: int
    fp: int
    fn: int
    tn: int
    detection_rate: float       # Recall = TP / (TP + FN)
    false_positive_rate: float  # FPR = FP / (FP + TN)
    false_negative_rate: float  # FNR = FN / (TP + FN)
    precision: float
    f1_score: float


# ==========================================
# E08: NaN / Inf 数值有效性检查
# ==========================================
def check_numeric_validity(values: Sequence[float]) -> NumericValidityReport:
    total = len(values)
    nan_indices: List[int] = []
    inf_indices: List[int] = []
    invalid_indices: List[int] = []

    for i, v in enumerate(values):
        fv = float(v)
        if math.isnan(fv):
            nan_indices.append(i)
            invalid_indices.append(i)
        elif math.isinf(fv):
            inf_indices.append(i)
            invalid_indices.append(i)

    valid_count = total - len(invalid_indices)
    valid_ratio = (valid_count / total) if total > 0 else 1.0
    return NumericValidityReport(
        total_count=total,
        valid_count=valid_count,
        nan_indices=nan_indices,
        inf_indices=inf_indices,
        invalid_indices=invalid_indices,
        valid_ratio=valid_ratio,
        is_all_valid=(len(invalid_indices) == 0),
    )


# ==========================================
# E01 / E02 / E03: 基础统计、百分位数与中位数
# ==========================================
def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] on a pre-sorted sequence."""
    if not sorted_values:
        raise ValueError("cannot compute percentile of an empty sequence")
    if not (0.0 <= q <= 100.0):
        raise ValueError("percentile q must be in [0, 100]")

    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])

    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def compute_basic_stats(values: Sequence[float], ddof: int = 0) -> BasicStatsReport:
    """Compute E01 (mean/var/std), E02 (P50/P95/P99), and E03 (median) on finite values."""
    if ddof < 0:
        raise ValueError("ddof must be non-negative")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        raise ValueError("no finite values available for statistics")
    if n <= ddof:
        raise ValueError(f"finite sample count ({n}) must be greater than ddof ({ddof})")

    mean_val = math.fsum(finite) / n
    sq_sum = math.fsum((x - mean_val) ** 2 for x in finite)
    var_val = sq_sum / (n - ddof)
    std_val = math.sqrt(var_val)

    sorted_finite = sorted(finite)
    p50 = percentile(sorted_finite, 50.0)
    p95 = percentile(sorted_finite, 95.0)
    p99 = percentile(sorted_finite, 99.0)

    return BasicStatsReport(
        count=n,
        mean=mean_val,
        variance=var_val,
        std=std_val,
        min_val=sorted_finite[0],
        max_val=sorted_finite[-1],
        median=p50,
        p50=p50,
        p95=p95,
        p99=p99,
    )


# ==========================================
# E07: 物理范围阈值检测
# ==========================================
def check_physical_range(
    values: Sequence[float],
    min_limit: Optional[float] = None,
    max_limit: Optional[float] = None,
    inclusive: bool = True,
) -> RangeCheckReport:
    if min_limit is not None and max_limit is not None and min_limit > max_limit:
        raise ValueError("min_limit must be <= max_limit")

    total = len(values)
    below: List[int] = []
    above: List[int] = []
    non_finite: List[int] = []
    violations: List[int] = []

    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            non_finite.append(i)
            violations.append(i)
            continue

        violated = False
        if min_limit is not None:
            if (fv < min_limit) if inclusive else (fv <= min_limit):
                below.append(i)
                violated = True
        if max_limit is not None:
            if (fv > max_limit) if inclusive else (fv >= max_limit):
                above.append(i)
                violated = True
        if violated:
            violations.append(i)

    rate = (len(violations) / total) if total > 0 else 0.0
    return RangeCheckReport(
        total_count=total,
        violation_indices=violations,
        below_min_indices=below,
        above_max_indices=above,
        non_finite_indices=non_finite,
        violation_rate=rate,
        is_within_range=(len(violations) == 0),
    )


# ==========================================
# E09: 一阶差分与变化率检测
# ==========================================
def detect_rate_of_change(
    values: Sequence[float],
    timestamps_s: Optional[Sequence[float]] = None,
    max_abs_diff: Optional[float] = None,
    max_abs_rate: Optional[float] = None,
) -> RateOfChangeReport:
    n = len(values)
    if timestamps_s is not None and len(timestamps_s) != n:
        raise ValueError("timestamps_s must have the same length as values")
    if max_abs_diff is not None and max_abs_diff < 0.0:
        raise ValueError("max_abs_diff must be non-negative")
    if max_abs_rate is not None and max_abs_rate < 0.0:
        raise ValueError("max_abs_rate must be non-negative")

    if n < 2:
        return RateOfChangeReport(first_diffs=[], rates=[], jump_indices=[])

    first_diffs: List[float] = []
    rates: List[float] = []
    jump_indices: List[int] = []

    for i in range(1, n):
        v_prev = float(values[i - 1])
        v_curr = float(values[i])
        if not (math.isfinite(v_prev) and math.isfinite(v_curr)):
            first_diffs.append(math.nan)
            rates.append(math.nan)
            continue

        diff = v_curr - v_prev
        first_diffs.append(diff)

        if timestamps_s is None:
            dt = 1.0
        else:
            dt = float(timestamps_s[i]) - float(timestamps_s[i - 1])

        if not math.isfinite(dt) or dt <= 0.0:
            rate = math.nan
        else:
            rate = diff / dt
        rates.append(rate)

        is_jump = False
        if max_abs_diff is not None and abs(diff) > max_abs_diff:
            is_jump = True
        if max_abs_rate is not None and math.isfinite(rate) and abs(rate) > max_abs_rate:
            is_jump = True
        if is_jump:
            jump_indices.append(i)

    return RateOfChangeReport(first_diffs=first_diffs, rates=rates, jump_indices=jump_indices)


# ==========================================
# E04 / E05 / E06: Z-score / IQR / MAD 异常检测
# ==========================================
def detect_anomalies_zscore(
    values: Sequence[float],
    threshold: float = 3.0,
) -> AnomalyDetectionResult:
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return AnomalyDetectionResult("zscore", [], [math.nan] * len(values), threshold)

    mean_val = math.fsum(finite) / len(finite)
    std_val = math.sqrt(math.fsum((x - mean_val) ** 2 for x in finite) / len(finite))

    scores: List[float] = []
    anomalies: List[int] = []
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue
        score = abs(fv - mean_val) / std_val if std_val > 0.0 else 0.0
        scores.append(score)
        if score > threshold:
            anomalies.append(i)

    return AnomalyDetectionResult("zscore", anomalies, scores, threshold)


def detect_anomalies_iqr(
    values: Sequence[float],
    k: float = 1.5,
) -> AnomalyDetectionResult:
    if k <= 0.0:
        raise ValueError("k must be positive")

    sorted_finite = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not sorted_finite:
        return AnomalyDetectionResult("iqr", [], [math.nan] * len(values), k)

    q1 = percentile(sorted_finite, 25.0)
    q3 = percentile(sorted_finite, 75.0)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    scores: List[float] = []
    anomalies: List[int] = []
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue

        if fv < lower:
            dist = lower - fv
            score = (q1 - fv) / iqr if iqr > 0.0 else math.inf
            anomalies.append(i)
            scores.append(score if dist > 0.0 else 0.0)
        elif fv > upper:
            dist = fv - upper
            score = (fv - q3) / iqr if iqr > 0.0 else math.inf
            anomalies.append(i)
            scores.append(score if dist > 0.0 else 0.0)
        else:
            scores.append(0.0)

    return AnomalyDetectionResult("iqr", anomalies, scores, k)


def detect_anomalies_mad(
    values: Sequence[float],
    threshold: float = 3.5,
) -> AnomalyDetectionResult:
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")

    sorted_finite = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not sorted_finite:
        return AnomalyDetectionResult("mad", [], [math.nan] * len(values), threshold)

    med = percentile(sorted_finite, 50.0)
    abs_devs = sorted(abs(x - med) for x in sorted_finite)
    mad = percentile(abs_devs, 50.0)

    # Normal-distribution consistency constant: Phi^-1(0.75) ≈ 0.67448975
    k_consistency = 0.6744897501960817
    scores: List[float] = []
    anomalies: List[int] = []

    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue
        dev = abs(fv - med)
        if mad > 0.0:
            score = k_consistency * dev / mad
        else:
            score = math.inf if dev > 0.0 else 0.0
        scores.append(score)
        if score > threshold:
            anomalies.append(i)

    return AnomalyDetectionResult("mad", anomalies, scores, threshold)


# ==========================================
# T09 异常检测量化评估与三法对比
# ==========================================
def evaluate_anomaly_detector(
    method: str,
    total_count: int,
    predicted_indices: Sequence[int],
    ground_truth_indices: Sequence[int],
) -> DetectorEvaluation:
    if total_count < 0:
        raise ValueError("total_count must be non-negative")

    pred_set: Set[int] = set(predicted_indices)
    gt_set: Set[int] = set(ground_truth_indices)

    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    tn = max(0, total_count - tp - fp - fn)

    positives = tp + fn
    negatives = fp + tn
    detection_rate = (tp / positives) if positives > 0 else 1.0
    fnr = (fn / positives) if positives > 0 else 0.0
    fpr = (fp / negatives) if negatives > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    f1 = (2.0 * precision * detection_rate / (precision + detection_rate)) if (precision + detection_rate) > 0 else 0.0

    return DetectorEvaluation(
        method=method,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        detection_rate=detection_rate,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        precision=precision,
        f1_score=f1,
    )


def compare_anomaly_detectors(
    values: Sequence[float],
    ground_truth_indices: Sequence[int],
    zscore_threshold: float = 3.0,
    iqr_k: float = 1.5,
    mad_threshold: float = 3.5,
) -> Dict[str, DetectorEvaluation]:
    n = len(values)
    z_res = detect_anomalies_zscore(values, threshold=zscore_threshold)
    iqr_res = detect_anomalies_iqr(values, k=iqr_k)
    mad_res = detect_anomalies_mad(values, threshold=mad_threshold)

    return {
        "zscore": evaluate_anomaly_detector("zscore", n, z_res.anomaly_indices, ground_truth_indices),
        "iqr": evaluate_anomaly_detector("iqr", n, iqr_res.anomaly_indices, ground_truth_indices),
        "mad": evaluate_anomaly_detector("mad", n, mad_res.anomaly_indices, ground_truth_indices),
    }


# ==========================================
# E10 / E11: 滑动均值滤波与指数移动平均（EMA）
# ==========================================
def moving_average_filter(values: Sequence[float], window_size: int) -> List[float]:
    """Causal trailing moving average filter (E10)."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    out: List[float] = []
    window: List[float] = []
    for v in values:
        fv = float(v)
        window.append(fv)
        if len(window) > window_size:
            window.pop(0)
        finite_win = [x for x in window if math.isfinite(x)]
        if not finite_win:
            out.append(math.nan)
        else:
            out.append(math.fsum(finite_win) / len(finite_win))
    return out


def ema_filter(values: Sequence[float], alpha: float) -> List[float]:
    """Causal exponential moving average filter (E11)."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    out: List[float] = []
    state: Optional[float] = None
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            out.append(math.nan if state is None else state)
            continue
        if state is None:
            state = fv
        else:
            state = alpha * fv + (1.0 - alpha) * state
        out.append(state)
    return out


def estimate_step_response_lag(
    filtered_values: Sequence[float],
    step_index: int,
    low_level: float,
    high_level: float,
    fraction: float = 0.5,
) -> Optional[int]:
    """Measure phase lag (in samples) for a filtered step signal to cross fraction of step height."""
    if not (0.0 < fraction < 1.0):
        raise ValueError("fraction must be in (0, 1)")
    if step_index < 0 or step_index >= len(filtered_values):
        raise ValueError("step_index out of range")

    target = low_level + fraction * (high_level - low_level)
    rising = high_level >= low_level
    for i in range(step_index, len(filtered_values)):
        v = float(filtered_values[i])
        if not math.isfinite(v):
            continue
        if (v >= target) if rising else (v <= target):
            return i - step_index
    return None
