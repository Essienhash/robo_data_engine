"""Offline QA statistics, anomaly detection, and smoothing filters (E01-E11).

Pure Python standard-library implementation with zero third-party dependencies,
designed for offline robotics data inspection, cleaning, and quantitative evaluation.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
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
# 内部参数校验辅助
# ==========================================
def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _abs_diff_frexp(a: float, b: float) -> tuple[float, int]:
    """Return (mantissa, exp) such that |a - b| == mantissa * 2**exp without float64 overflow."""
    if a == b:
        return 0.0, 0
    diff = a - b
    if math.isfinite(diff):
        return math.frexp(abs(diff))
    # Overflow only occurs when a and b have opposite signs and large magnitude (>= 2**970),
    # so halving both via ldexp is bit-exact and guaranteed finite.
    half_diff = abs(math.ldexp(a, -1) - math.ldexp(b, -1))
    m, e = math.frexp(half_diff)
    return m, e + 1


def _safe_ldexp(mantissa: float, exp: int) -> float:
    """Compute mantissa * 2**exp, saturating overflow to +/-inf."""
    if mantissa == 0.0:
        return 0.0
    try:
        return math.ldexp(mantissa, exp)
    except OverflowError:
        return math.inf if mantissa > 0.0 else -math.inf


def _anchored_scaled_deviations(finite: Sequence[float]) -> tuple[List[float], float, float]:
    """Center finite values around finite[0] (when non-overflowing) and scale to [-1, 1].

    Returns (scaled_values, mean_scaled, scale_factor) where original deviations satisfy
    x_i - mean_x == (scaled_values[i] - mean_scaled) * scale_factor.
    """
    anchor = finite[0]
    diffs = [x - anchor for x in finite]
    if all(math.isfinite(d) for d in diffs):
        max_d = max(abs(d) for d in diffs)
        if max_d == 0.0:
            return [0.0] * len(finite), 0.0, 0.0
        scaled = [d / max_d for d in diffs]
        mean_s = math.fsum(scaled) / len(scaled)
        return scaled, mean_s, max_d

    # Fallback when x - anchor overflows float (e.g., values spanning -1e308..+1e308)
    scale = max(abs(x) for x in finite)
    scaled = [x / scale for x in finite]
    mean_s = math.fsum(scaled) / len(scaled)
    return scaled, mean_s, scale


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
    v_lo = float(sorted_values[lo])
    v_hi = float(sorted_values[hi])
    if lo == hi or v_lo == v_hi:
        return v_lo
    frac = pos - lo
    diff = v_hi - v_lo
    if math.isfinite(diff):
        return v_lo + frac * diff
    return v_lo * (1.0 - frac) + v_hi * frac


def compute_basic_stats(values: Sequence[float], ddof: int = 0) -> BasicStatsReport:
    """Compute E01 (mean/var/std), E02 (P50/P95/P99), and E03 (median) on finite values."""
    ddof = _require_int(ddof, "ddof")
    if ddof < 0:
        raise ValueError("ddof must be non-negative")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        raise ValueError("no finite values available for statistics")
    if n <= ddof:
        raise ValueError(f"finite sample count ({n}) must be greater than ddof ({ddof})")

    # Compute mean via exact rational accumulation, and std via anchored scaling so
    # tiny variances (e.g. [0.0, 1e-200]) do not underflow std to 0.0.
    mean_val = statistics.mean(finite)
    scaled, mean_s, scale = _anchored_scaled_deviations(finite)
    if scale == 0.0:
        std_val = 0.0
        var_val = 0.0
    else:
        std_s = math.sqrt(math.fsum((s - mean_s) ** 2 for s in scaled) / (n - ddof))
        std_val = std_s * scale
        if not math.isfinite(std_val):
            raise OverflowError("standard deviation exceeds the floating-point range")
        var_val = std_val * std_val
        if not math.isfinite(var_val):
            raise OverflowError("variance exceeds the floating-point range")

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
    if any(limit is not None and not math.isfinite(limit) for limit in (min_limit, max_limit)):
        raise ValueError("range limits must be finite")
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
    if max_abs_diff is not None and (not math.isfinite(max_abs_diff) or max_abs_diff < 0.0):
        raise ValueError("max_abs_diff must be non-negative")
    if max_abs_rate is not None and (not math.isfinite(max_abs_rate) or max_abs_rate < 0.0):
        raise ValueError("max_abs_rate must be non-negative")

    if timestamps_s is not None:
        times = [float(t) for t in timestamps_s]
        if any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("timestamps_s must be finite and strictly increasing")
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
            dt = times[i] - times[i - 1]
            if not math.isfinite(dt):
                raise ValueError("timestamp interval exceeds the floating-point range")

        if math.isfinite(diff):
            rate = diff / dt
        else:
            scale = max(abs(v_curr), abs(v_prev))
            scaled_diff = (v_curr / scale) - (v_prev / scale)
            rate = scaled_diff * (scale / dt)
        rates.append(rate)

        is_jump = False
        if max_abs_diff is not None and abs(diff) > max_abs_diff:
            is_jump = True
        if max_abs_rate is not None and abs(rate) > max_abs_rate:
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
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return AnomalyDetectionResult("zscore", [], [math.nan] * len(values), threshold)

    scaled, mean_s, scale = _anchored_scaled_deviations(finite)
    if scale == 0.0:
        scores = [0.0 if math.isfinite(float(v)) else math.nan for v in values]
        return AnomalyDetectionResult("zscore", [], scores, threshold)

    std_s = math.sqrt(math.fsum((x - mean_s) ** 2 for x in scaled) / len(scaled))

    scores: List[float] = []
    anomalies: List[int] = []
    finite_idx = 0
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue
        score = abs(scaled[finite_idx] - mean_s) / std_s if std_s > 0.0 else 0.0
        finite_idx += 1
        scores.append(score)
        if score > threshold:
            anomalies.append(i)

    return AnomalyDetectionResult("zscore", anomalies, scores, threshold)


def detect_anomalies_iqr(
    values: Sequence[float],
    k: float = 1.5,
) -> AnomalyDetectionResult:
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError("k must be positive")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return AnomalyDetectionResult("iqr", [], [math.nan] * len(values), k)

    sorted_finite = sorted(finite)
    q1 = percentile(sorted_finite, 25.0)
    q3 = percentile(sorted_finite, 75.0)
    m_iqr, e_iqr = _abs_diff_frexp(q3, q1)

    scores: List[float] = []
    anomalies: List[int] = []
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue

        if fv < q1:
            if m_iqr == 0.0:
                anomalies.append(i)
                scores.append(math.inf)
            else:
                m_num, e_num = _abs_diff_frexp(q1, fv)
                ratio = _safe_ldexp(m_num / m_iqr, e_num - e_iqr)
                if ratio > k:
                    anomalies.append(i)
                    scores.append(ratio)
                else:
                    scores.append(0.0)
        elif fv > q3:
            if m_iqr == 0.0:
                anomalies.append(i)
                scores.append(math.inf)
            else:
                m_num, e_num = _abs_diff_frexp(fv, q3)
                ratio = _safe_ldexp(m_num / m_iqr, e_num - e_iqr)
                if ratio > k:
                    anomalies.append(i)
                    scores.append(ratio)
                else:
                    scores.append(0.0)
        else:
            scores.append(0.0)

    return AnomalyDetectionResult("iqr", anomalies, scores, k)


def detect_anomalies_mad(
    values: Sequence[float],
    threshold: float = 3.5,
) -> AnomalyDetectionResult:
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive")

    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return AnomalyDetectionResult("mad", [], [math.nan] * len(values), threshold)

    sorted_finite = sorted(finite)
    med = percentile(sorted_finite, 50.0)
    raw_devs = [abs(x - med) for x in sorted_finite]

    # Normal-distribution consistency constant: Phi^-1(0.75) ≈ 0.67448975
    k_consistency = 0.6744897501960817

    if all(math.isfinite(d) for d in raw_devs):
        mad = percentile(sorted(raw_devs), 50.0)
        m_mad, e_mad = math.frexp(mad)
    else:
        # Overflow in x - med only happens when |med| >= 2**970, so halving via ldexp is exact.
        half_med = math.ldexp(med, -1)
        half_devs = sorted(abs(math.ldexp(x, -1) - half_med) for x in sorted_finite)
        mad_half = percentile(half_devs, 50.0)
        m_mad, e_mad = math.frexp(mad_half)
        if m_mad > 0.0:
            e_mad += 1

    scores: List[float] = []
    anomalies: List[int] = []
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            scores.append(math.nan)
            continue
        m_dev, e_dev = _abs_diff_frexp(fv, med)
        if m_dev == 0.0:
            score = 0.0
        elif m_mad == 0.0:
            score = math.inf
        else:
            score = _safe_ldexp(k_consistency * (m_dev / m_mad), e_dev - e_mad)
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
    """Evaluate binary anomaly predictions over [0, total_count); zero-division metrics return 0.0."""
    total_count = _require_int(total_count, "total_count")
    if total_count < 0:
        raise ValueError("total_count must be non-negative")

    pred_set: Set[int] = set()
    for idx in predicted_indices:
        iv = _require_int(idx, "predicted index")
        if not (0 <= iv < total_count):
            raise ValueError("indices must be integers in [0, total_count)")
        pred_set.add(iv)

    gt_set: Set[int] = set()
    for idx in ground_truth_indices:
        iv = _require_int(idx, "ground truth index")
        if not (0 <= iv < total_count):
            raise ValueError("indices must be integers in [0, total_count)")
        gt_set.add(iv)

    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    tn = max(0, total_count - tp - fp - fn)

    positives = tp + fn
    negatives = fp + tn
    detection_rate = (tp / positives) if positives > 0 else 0.0
    fnr = (fn / positives) if positives > 0 else 0.0
    fpr = (fp / negatives) if negatives > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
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
    """Compare E04/E05/E06 strictly over finite samples (excluding NaN/Inf from TN)."""
    n = len(values)
    finite_map: Dict[int, int] = {}
    for orig_idx, v in enumerate(values):
        if math.isfinite(float(v)):
            finite_map[orig_idx] = len(finite_map)

    mapped_gt: List[int] = []
    for idx in ground_truth_indices:
        iv = _require_int(idx, "ground truth index")
        if not (0 <= iv < n):
            raise ValueError("ground_truth_indices must be integers in [0, len(values))")
        if iv not in finite_map:
            raise ValueError("ground_truth_indices cannot reference non-finite samples")
        mapped_gt.append(finite_map[iv])

    finite_count = len(finite_map)
    z_res = detect_anomalies_zscore(values, threshold=zscore_threshold)
    iqr_res = detect_anomalies_iqr(values, k=iqr_k)
    mad_res = detect_anomalies_mad(values, threshold=mad_threshold)

    return {
        "zscore": evaluate_anomaly_detector(
            "zscore", finite_count, [finite_map[i] for i in z_res.anomaly_indices], mapped_gt
        ),
        "iqr": evaluate_anomaly_detector(
            "iqr", finite_count, [finite_map[i] for i in iqr_res.anomaly_indices], mapped_gt
        ),
        "mad": evaluate_anomaly_detector(
            "mad", finite_count, [finite_map[i] for i in mad_res.anomaly_indices], mapped_gt
        ),
    }


# ==========================================
# E10 / E11: 滑动均值滤波与指数移动平均（EMA）
# ==========================================
def moving_average_filter(values: Sequence[float], window_size: int) -> List[float]:
    """Causal trailing moving average filter (E10)."""
    window_size = _require_int(window_size, "window_size")
    if window_size <= 0:
        raise ValueError("window_size must be a positive integer")

    out: List[float] = []
    window = deque()
    # Every finite binary64 value is an integer multiple of 2**-1074.
    # An integer sum makes removal exact and avoids cancellation and float overflow.
    total = 0
    count = 0

    def units(x: float) -> int:
        numerator, denominator = x.as_integer_ratio()
        return numerator << (1074 - (denominator.bit_length() - 1))

    for v in values:
        fv = float(v)
        if len(window) == window_size:
            old = window.popleft()
            if math.isfinite(old):
                total -= units(old)
                count -= 1
        window.append(fv)
        if math.isfinite(fv):
            total += units(fv)
            count += 1
        out.append(total / (count << 1074) if count else math.nan)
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
        elif fv != state:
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
    step_index = _require_int(step_index, "step_index")
    if not (0.0 < fraction < 1.0):
        raise ValueError("fraction must be in (0, 1)")
    if step_index < 0 or step_index >= len(filtered_values):
        raise ValueError("step_index out of range")
    if not (math.isfinite(low_level) and math.isfinite(high_level)) or low_level == high_level:
        raise ValueError("step levels must be finite and distinct")

    rising = high_level > low_level
    m_span, e_span = _abs_diff_frexp(high_level, low_level)

    for i in range(step_index, len(filtered_values)):
        v = float(filtered_values[i])
        if not math.isfinite(v):
            continue
        if rising:
            if v <= low_level:
                continue
            if v >= high_level:
                return i - step_index
            m_prog, e_prog = _abs_diff_frexp(v, low_level)
        else:
            if v >= low_level:
                continue
            if v <= high_level:
                return i - step_index
            m_prog, e_prog = _abs_diff_frexp(low_level, v)

        progress = _safe_ldexp(m_prog / m_span, e_prog - e_span)
        if progress >= fraction:
            return i - step_index
    return None
