#pragma once

#include "include/sync/nearest_neighbor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace robo_sync {

// ==========================================
// D03 重采样质量标记与模式枚举（为 F05 数据质量标签铺垫）
// ==========================================
enum class ResampleQuality {
    RAW,          // 目标时刻精确命中原始采样帧
    INTERPOLATED, // 经线性插值或 SLERP 插值生成
    ZOH,          // 经零阶保持（最近历史帧）生成
    INVALID_GAP   // 超出 max_gap_ns、越界或无可用历史帧，拒绝输出
};

enum class ResampleMode {
    Linear,        // D01 线性插值
    ZeroOrderHold, // D02 零阶保持（严格因果）
    Slerp          // D04 四元数球面线性插值
};

// D04 单位四元数 (w, x, y, z)
struct Quaternion {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    double norm() const noexcept {
        return std::sqrt(w * w + x * x + y * y + z * z);
    }

    Quaternion normalized() const {
        if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            throw std::invalid_argument("quaternion components must be finite");
        }
        const double n = norm();
        if (!std::isfinite(n) || !(n > 0.0)) {
            throw std::invalid_argument("quaternion norm must be finite and positive");
        }
        return Quaternion{w / n, x / n, y / n, z / n};
    }

    static double dot(const Quaternion& a, const Quaternion& b) noexcept {
        return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    }
};

template <typename T>
struct ResampledSample {
    int64_t timestamp_ns = 0;
    T value{};
    bool is_valid = false;
    ResampleQuality quality = ResampleQuality::INVALID_GAP;
    uint64_t gap_ns = 0; // Linear/Slerp 为 t1 - t0；ZOH 为 t - t0
};

namespace detail {

inline void validate_max_gap(int64_t max_gap_ns) {
    if (max_gap_ns < 0) {
        throw std::invalid_argument("max_gap_ns must be non-negative");
    }
}

inline bool is_finite_value(double v) noexcept {
    return std::isfinite(v);
}

template <size_t N>
bool is_finite_value(const std::array<double, N>& v) noexcept {
    for (double elem : v) {
        if (!std::isfinite(elem)) return false;
    }
    return true;
}

inline bool is_finite_value(const std::vector<double>& v) noexcept {
    for (double elem : v) {
        if (!std::isfinite(elem)) return false;
    }
    return true;
}

inline bool is_finite_value(const Quaternion& q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) &&
           std::isfinite(q.norm()) && q.norm() > 0.0;
}

template <typename T,
          typename = std::enable_if_t<!std::is_same<std::decay_t<T>, double>::value &&
                                      !std::is_same<std::decay_t<T>, std::vector<double>>::value &&
                                      !std::is_same<std::decay_t<T>, Quaternion>::value>>
bool is_finite_value(const T&) noexcept {
    return true;
}

// 防溢出双边加权线性插值：避免 v1 - v0 在 -DBL_MAX / +DBL_MAX 时溢出为 ±inf
inline double linear_blend(double v0, double v1, double alpha) noexcept {
    if (v0 == v1) return v0;
    return (1.0 - alpha) * v0 + alpha * v1;
}

template <size_t N>
std::array<double, N> linear_blend(const std::array<double, N>& v0,
                                   const std::array<double, N>& v1,
                                   double alpha) noexcept {
    std::array<double, N> out{};
    for (size_t i = 0; i < N; ++i) {
        out[i] = linear_blend(v0[i], v1[i], alpha);
    }
    return out;
}

inline std::vector<double> linear_blend(const std::vector<double>& v0,
                                        const std::vector<double>& v1,
                                        double alpha) {
    if (v0.size() != v1.size()) {
        throw std::invalid_argument("linear interpolation vectors must have identical dimensions");
    }
    std::vector<double> out(v0.size());
    for (size_t i = 0; i < v0.size(); ++i) {
        out[i] = linear_blend(v0[i], v1[i], alpha);
    }
    return out;
}

template <typename T>
struct is_linear_interpolatable : std::false_type {};

template <>
struct is_linear_interpolatable<double> : std::true_type {};

template <>
struct is_linear_interpolatable<std::vector<double>> : std::true_type {};

template <size_t N>
struct is_linear_interpolatable<std::array<double, N>> : std::true_type {};

} // namespace detail

// ==========================================
// D01 线性插值 + D05 最大插值间隔约束
// ==========================================
template <typename T>
ResampledSample<T> interpolate_linear(int64_t target_ts,
                                      int64_t t0, const T& v0,
                                      int64_t t1, const T& v1,
                                      int64_t max_gap_ns) {
    detail::validate_max_gap(max_gap_ns);
    ResampledSample<T> out;
    out.timestamp_ns = target_ts;

    if (target_ts < t0 || target_ts > t1 || t1 < t0) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    // 优先处理精确端点命中：已有原始采样，不受跨区间 max_gap_ns 限制
    if (t1 == t0 || target_ts == t0) {
        if (!detail::is_finite_value(v0)) {
            out.is_valid = false;
            out.quality = ResampleQuality::INVALID_GAP;
            return out;
        }
        out.value = v0;
        out.is_valid = true;
        out.quality = ResampleQuality::RAW;
        out.gap_ns = 0;
        return out;
    }
    if (target_ts == t1) {
        if (!detail::is_finite_value(v1)) {
            out.is_valid = false;
            out.quality = ResampleQuality::INVALID_GAP;
            return out;
        }
        out.value = v1;
        out.is_valid = true;
        out.quality = ResampleQuality::RAW;
        out.gap_ns = 0;
        return out;
    }

    const uint64_t gap = detail::safe_abs_diff(t1, t0);
    out.gap_ns = gap;
    if (gap > static_cast<uint64_t>(max_gap_ns)) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    if (!detail::is_finite_value(v0) || !detail::is_finite_value(v1)) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    const double alpha = static_cast<double>(
        static_cast<long double>(detail::safe_abs_diff(target_ts, t0)) /
        static_cast<long double>(gap));
    T blended = detail::linear_blend(v0, v1, alpha);
    if (!detail::is_finite_value(blended)) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }
    out.value = std::move(blended);
    out.is_valid = true;
    out.quality = ResampleQuality::INTERPOLATED;
    return out;
}

// ==========================================
// D02 零阶保持（ZOH，严格因果）
// ==========================================
template <typename T>
ResampledSample<T> zero_order_hold(int64_t target_ts,
                                   int64_t t0, const T& v0,
                                   int64_t max_gap_ns) {
    detail::validate_max_gap(max_gap_ns);
    ResampledSample<T> out;
    out.timestamp_ns = target_ts;

    if (target_ts < t0) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    const uint64_t gap = detail::safe_abs_diff(target_ts, t0);
    out.gap_ns = gap;
    if (gap > static_cast<uint64_t>(max_gap_ns) || !detail::is_finite_value(v0)) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    out.value = v0;
    out.is_valid = true;
    out.quality = (gap == 0) ? ResampleQuality::RAW : ResampleQuality::ZOH;
    return out;
}

// ==========================================
// D04 四元数球面线性插值（SLERP + 最短路径 + NLERP 退化）
// ==========================================
inline Quaternion slerp_quaternion(const Quaternion& q0, const Quaternion& q1, double alpha) {
    const Quaternion a = q0.normalized();
    Quaternion b = q1.normalized();

    double dot = Quaternion::dot(a, b);
    if (dot < 0.0) {
        b.w = -b.w;
        b.x = -b.x;
        b.y = -b.y;
        b.z = -b.z;
        dot = -dot;
    }

    constexpr double kNlerpThreshold = 1.0 - 1e-6;
    if (dot > kNlerpThreshold) {
        Quaternion nlerp{
            a.w + alpha * (b.w - a.w),
            a.x + alpha * (b.x - a.x),
            a.y + alpha * (b.y - a.y),
            a.z + alpha * (b.z - a.z)
        };
        return nlerp.normalized();
    }

    if (dot > 1.0) dot = 1.0;
    const double theta = std::acos(dot);
    const double sin_theta = std::sin(theta);
    const double w0 = std::sin((1.0 - alpha) * theta) / sin_theta;
    const double w1 = std::sin(alpha * theta) / sin_theta;

    Quaternion res{
        w0 * a.w + w1 * b.w,
        w0 * a.x + w1 * b.x,
        w0 * a.y + w1 * b.y,
        w0 * a.z + w1 * b.z
    };
    return res.normalized();
}

inline ResampledSample<Quaternion> interpolate_slerp(int64_t target_ts,
                                                     int64_t t0, const Quaternion& q0,
                                                     int64_t t1, const Quaternion& q1,
                                                     int64_t max_gap_ns) {
    detail::validate_max_gap(max_gap_ns);
    ResampledSample<Quaternion> out;
    out.timestamp_ns = target_ts;

    if (target_ts < t0 || target_ts > t1 || t1 < t0) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    // 优先处理精确端点命中
    if (t1 == t0 || target_ts == t0) {
        if (!detail::is_finite_value(q0)) {
            out.is_valid = false;
            out.quality = ResampleQuality::INVALID_GAP;
            return out;
        }
        out.value = q0.normalized();
        out.is_valid = true;
        out.quality = ResampleQuality::RAW;
        out.gap_ns = 0;
        return out;
    }
    if (target_ts == t1) {
        if (!detail::is_finite_value(q1)) {
            out.is_valid = false;
            out.quality = ResampleQuality::INVALID_GAP;
            return out;
        }
        out.value = q1.normalized();
        out.is_valid = true;
        out.quality = ResampleQuality::RAW;
        out.gap_ns = 0;
        return out;
    }

    const uint64_t gap = detail::safe_abs_diff(t1, t0);
    out.gap_ns = gap;
    if (gap > static_cast<uint64_t>(max_gap_ns) ||
        !detail::is_finite_value(q0) || !detail::is_finite_value(q1)) {
        out.is_valid = false;
        out.quality = ResampleQuality::INVALID_GAP;
        return out;
    }

    const double alpha = static_cast<double>(
        static_cast<long double>(detail::safe_abs_diff(target_ts, t0)) /
        static_cast<long double>(gap));
    out.value = slerp_quaternion(q0, q1, alpha);
    out.is_valid = true;
    out.quality = ResampleQuality::INTERPOLATED;
    return out;
}

// ==========================================
// D03 统一时间序列重采样器
// ==========================================
class TimeSeriesResampler {
public:
    explicit TimeSeriesResampler(int64_t max_gap_ns)
        : max_gap_ns_(max_gap_ns) {
        detail::validate_max_gap(max_gap_ns);
    }

    int64_t max_gap_ns() const noexcept { return max_gap_ns_; }

    // 统一批量重采样：
    // - source 必须按 timestamp_ns 非降序排列，否则抛出 std::invalid_argument。
    // - 支持 Linear (double / std::array<double, N> / std::vector<double>)、
    //   ZeroOrderHold (任意可拷贝类型 T) 与 Slerp (Quaternion)。
    template <typename T>
    std::vector<ResampledSample<T>> resample(
        const std::vector<StampedSample<T>>& source,
        const std::vector<int64_t>& target_timestamps,
        ResampleMode mode) const
    {
        if (!detail::is_sorted_by_timestamp(source.begin(), source.end(), detail::DefaultTimestampProj{})) {
            throw std::invalid_argument("source samples must be sorted in nondecreasing timestamp order");
        }

        std::vector<ResampledSample<T>> results;
        results.reserve(target_timestamps.size());

        if (source.empty()) {
            for (int64_t t : target_timestamps) {
                ResampledSample<T> invalid;
                invalid.timestamp_ns = t;
                invalid.is_valid = false;
                invalid.quality = ResampleQuality::INVALID_GAP;
                results.push_back(std::move(invalid));
            }
            return results;
        }

        for (int64_t t : target_timestamps) {
            if (mode == ResampleMode::ZeroOrderHold) {
                auto it = std::upper_bound(
                    source.begin(), source.end(), t,
                    [](int64_t val, const StampedSample<T>& s) { return val < s.timestamp_ns; });
                if (it == source.begin()) {
                    ResampledSample<T> invalid;
                    invalid.timestamp_ns = t;
                    invalid.is_valid = false;
                    invalid.quality = ResampleQuality::INVALID_GAP;
                    results.push_back(std::move(invalid));
                } else {
                    const auto& prev = *std::prev(it);
                    results.push_back(zero_order_hold(t, prev.timestamp_ns, prev.data, max_gap_ns_));
                }
                continue;
            }

            // Linear 或 Slerp：查找首个 >= t 的位置
            auto it = std::lower_bound(
                source.begin(), source.end(), t,
                [](const StampedSample<T>& s, int64_t val) { return s.timestamp_ns < val; });

            if (it == source.end()) {
                ResampledSample<T> invalid;
                invalid.timestamp_ns = t;
                invalid.is_valid = false;
                invalid.quality = ResampleQuality::INVALID_GAP;
                results.push_back(std::move(invalid));
                continue;
            }

            if (it->timestamp_ns == t) {
                if constexpr (std::is_same<T, Quaternion>::value) {
                    if (mode == ResampleMode::Slerp) {
                        results.push_back(interpolate_slerp(t, t, it->data, t, it->data, max_gap_ns_));
                        continue;
                    }
                }
                ResampledSample<T> raw;
                raw.timestamp_ns = t;
                if (!detail::is_finite_value(it->data)) {
                    raw.is_valid = false;
                    raw.quality = ResampleQuality::INVALID_GAP;
                } else {
                    raw.value = it->data;
                    raw.is_valid = true;
                    raw.quality = ResampleQuality::RAW;
                }
                raw.gap_ns = 0;
                results.push_back(std::move(raw));
                continue;
            }

            if (it == source.begin()) {
                ResampledSample<T> invalid;
                invalid.timestamp_ns = t;
                invalid.is_valid = false;
                invalid.quality = ResampleQuality::INVALID_GAP;
                results.push_back(std::move(invalid));
                continue;
            }

            const auto& prev = *std::prev(it);
            const auto& next = *it;
            if constexpr (std::is_same<T, Quaternion>::value) {
                if (mode == ResampleMode::Slerp) {
                    results.push_back(
                        interpolate_slerp(t, prev.timestamp_ns, prev.data, next.timestamp_ns, next.data, max_gap_ns_));
                    continue;
                }
                throw std::invalid_argument("Quaternion requires ResampleMode::Slerp or ZeroOrderHold");
            } else if constexpr (detail::is_linear_interpolatable<T>::value) {
                if (mode == ResampleMode::Slerp) {
                    throw std::invalid_argument("ResampleMode::Slerp is only valid for Quaternion samples");
                }
                results.push_back(
                    interpolate_linear(t, prev.timestamp_ns, prev.data, next.timestamp_ns, next.data, max_gap_ns_));
            } else {
                throw std::invalid_argument("type T only supports ResampleMode::ZeroOrderHold");
            }
        }

        return results;
    }

private:
    int64_t max_gap_ns_ = 0;
};

} // namespace robo_sync
