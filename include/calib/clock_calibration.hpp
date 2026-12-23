#pragma once

#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace robo_sync {

namespace detail {

// 有符号饱和加偏移：复用已有 saturating_add_nonnegative / saturating_sub_nonnegative，
// 并安全处理 offset_ns == INT64_MIN 的极端边界。
inline int64_t saturating_add_signed(int64_t value, int64_t offset_ns) noexcept {
    if (offset_ns >= 0) {
        return saturating_add_nonnegative(value, offset_ns);
    }
    constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
    if (offset_ns == kMin) {
        return value < 0 ? kMin : value + kMin;
    }
    return saturating_sub_nonnegative(value, -offset_ns);
}

// 安全计算两个 int64_t 的有符号差值（返回 long double，避免 int64_t 相减溢出 UB）
inline long double safe_signed_diff_ld(int64_t a, int64_t b) noexcept {
    const uint64_t abs_diff = safe_abs_diff(a, b);
    return (a >= b) ? static_cast<long double>(abs_diff)
                    : -static_cast<long double>(abs_diff);
}

// 将 long double 饱和四舍五入转换为 int64_t
inline int64_t saturating_round_to_int64(long double value) noexcept {
    constexpr long double kMin = static_cast<long double>(std::numeric_limits<int64_t>::min());
    constexpr long double kMax = static_cast<long double>(std::numeric_limits<int64_t>::max());
    if (value <= kMin) {
        return std::numeric_limits<int64_t>::min();
    }
    if (value >= kMax) {
        return std::numeric_limits<int64_t>::max();
    }
    return static_cast<int64_t>(std::llround(value));
}

// 默认可写时间戳访问器：支持 int64_t& 与 StampedSample<T>& 原地修改
struct DefaultMutableTimestampAccessor {
    int64_t& operator()(int64_t& ts) const noexcept { return ts; }

    template <typename T>
    int64_t& operator()(StampedSample<T>& sample) const noexcept {
        return sample.timestamp_ns;
    }
};

} // namespace detail

// ==========================================
// C01 固定时钟偏移补偿（防溢出饱和加减）
// ==========================================
inline int64_t apply_fixed_offset(int64_t timestamp_ns, int64_t offset_ns) noexcept {
    return detail::saturating_add_signed(timestamp_ns, offset_ns);
}

// 原地零拷贝对随机访问区间施加固定偏移 offset_ns
template <typename RandomIt, typename Accessor = detail::DefaultMutableTimestampAccessor>
void apply_fixed_offset(RandomIt first, RandomIt last, int64_t offset_ns, Accessor accessor = {}) {
    detail::require_random_access_iterator<RandomIt>();
    for (auto it = first; it != last; ++it) {
        int64_t& ts = accessor(*it);
        ts = detail::saturating_add_signed(ts, offset_ns);
    }
}

// 原地零拷贝对容器施加固定偏移 offset_ns
template <typename Container, typename Accessor = detail::DefaultMutableTimestampAccessor,
          typename = std::enable_if_t<!std::is_integral<std::decay_t<Container>>::value>>
void apply_fixed_offset(Container& seq, int64_t offset_ns, Accessor accessor = {}) {
    apply_fixed_offset(seq.begin(), seq.end(), offset_ns, accessor);
}

// ==========================================
// C02 / C03 线性时钟漂移校准（最小二乘拟合 + 映射）
// ==========================================
struct ClockCalibrationResult {
    double slope = 1.0;            // 斜率 a（master ≈ a * slave + b）
    double drift_ppm = 0.0;        // 时钟漂移率 (a - 1.0) * 1e6 (ppm)
    double offset_ns = 0.0;        // 截距 b (ns)
    double rmse_ms = 0.0;          // 拟合残差均方根误差 (ms)
    double max_abs_error_ms = 0.0; // 拟合最大绝对残差 (ms)
    size_t sample_count = 0;       // 参与拟合的样本对数
};

// 线性时钟校准器：
// - 模型：master_ts ≈ a * slave_ts + b
// - 数值稳定性：先相对首样本锚点 (x0, y0) 做整数平移，再按均值 (mean_u, mean_v) 中心化计算
//   a = sum(dx * dy) / sum(dx^2) 与 b = y0 + mean_v - a * (x0 + mean_u)，
//   保证 Unix 纳秒纪元时间戳（~1.7e18 ns）下依然具备亚纳秒级拟合与映射精度。
class LinearClockCalibrator {
public:
    template <typename SlaveIt, typename MasterIt,
              typename SlaveProj = detail::DefaultTimestampProj,
              typename MasterProj = detail::DefaultTimestampProj,
              typename = std::enable_if_t<detail::is_iterator<SlaveIt>::value &&
                                          detail::is_iterator<MasterIt>::value>>
    ClockCalibrationResult fit(SlaveIt slave_first, SlaveIt slave_last,
                               MasterIt master_first, MasterIt master_last,
                               SlaveProj slave_proj = {}, MasterProj master_proj = {}) {
        detail::require_random_access_iterator<SlaveIt>();
        detail::require_random_access_iterator<MasterIt>();

        const size_t n = static_cast<size_t>(std::distance(slave_first, slave_last));
        const size_t m = static_cast<size_t>(std::distance(master_first, master_last));
        if (n != m) {
            throw std::invalid_argument("slave_ts and master_ts must have the same length");
        }
        if (n < 2) {
            throw std::invalid_argument("at least 2 timestamp pairs are required for linear calibration");
        }

        const int64_t anchor_x = slave_proj(*slave_first);
        const int64_t anchor_y = master_proj(*master_first);

        // 第一遍：相对锚点计算均值 mean_u, mean_v
        long double sum_u = 0.0L;
        long double sum_v = 0.0L;
        for (size_t i = 0; i < n; ++i) {
            const int64_t x = slave_proj(*(slave_first + static_cast<std::ptrdiff_t>(i)));
            const int64_t y = master_proj(*(master_first + static_cast<std::ptrdiff_t>(i)));
            sum_u += detail::safe_signed_diff_ld(x, anchor_x);
            sum_v += detail::safe_signed_diff_ld(y, anchor_y);
        }
        const long double mean_u = sum_u / static_cast<long double>(n);
        const long double mean_v = sum_v / static_cast<long double>(n);

        // 第二遍：中心化最小二乘计算斜率 a = sum(dx * dy) / sum(dx^2)
        long double sum_dx_dy = 0.0L;
        long double sum_dx2 = 0.0L;
        for (size_t i = 0; i < n; ++i) {
            const int64_t x = slave_proj(*(slave_first + static_cast<std::ptrdiff_t>(i)));
            const int64_t y = master_proj(*(master_first + static_cast<std::ptrdiff_t>(i)));
            const long double dx = detail::safe_signed_diff_ld(x, anchor_x) - mean_u;
            const long double dy = detail::safe_signed_diff_ld(y, anchor_y) - mean_v;
            sum_dx_dy += dx * dy;
            sum_dx2 += dx * dx;
        }

        if (sum_dx2 == 0.0L) {
            throw std::invalid_argument("slave timestamps must not all be identical (zero variance)");
        }

        const long double slope_ld = sum_dx_dy / sum_dx2;

        // 第三遍：计算拟合残差指标 rmse_ms 与 max_abs_error_ms
        long double sum_sq_err_ns2 = 0.0L;
        long double max_abs_err_ns = 0.0L;
        for (size_t i = 0; i < n; ++i) {
            const int64_t x = slave_proj(*(slave_first + static_cast<std::ptrdiff_t>(i)));
            const int64_t y = master_proj(*(master_first + static_cast<std::ptrdiff_t>(i)));
            const long double dx = detail::safe_signed_diff_ld(x, anchor_x) - mean_u;
            const long double dy = detail::safe_signed_diff_ld(y, anchor_y) - mean_v;
            const long double err_ns = dy - slope_ld * dx;
            sum_sq_err_ns2 += err_ns * err_ns;
            const long double abs_err_ns = err_ns < 0.0L ? -err_ns : err_ns;
            if (abs_err_ns > max_abs_err_ns) {
                max_abs_err_ns = abs_err_ns;
            }
        }

        anchor_x_ = anchor_x;
        anchor_y_ = anchor_y;
        mean_u_ = mean_u;
        mean_v_ = mean_v;
        slope_ld_ = slope_ld;
        is_fitted_ = true;

        // 截距 b = (anchor_y + mean_v) - a * (anchor_x + mean_u)
        const long double intercept_ld =
            (static_cast<long double>(anchor_y) + mean_v) -
            slope_ld * (static_cast<long double>(anchor_x) + mean_u);

        result_.slope = static_cast<double>(slope_ld);
        result_.drift_ppm = static_cast<double>((slope_ld - 1.0L) * 1'000'000.0L);
        result_.offset_ns = static_cast<double>(intercept_ld);
        result_.rmse_ms = static_cast<double>(
            std::sqrt(sum_sq_err_ns2 / static_cast<long double>(n)) / 1'000'000.0L);
        result_.max_abs_error_ms = static_cast<double>(max_abs_err_ns / 1'000'000.0L);
        result_.sample_count = n;
        return result_;
    }

    template <typename SlaveContainer, typename MasterContainer,
              typename SlaveProj = detail::DefaultTimestampProj,
              typename MasterProj = detail::DefaultTimestampProj>
    ClockCalibrationResult fit(const SlaveContainer& slave_ts,
                               const MasterContainer& master_ts,
                               SlaveProj slave_proj = {},
                               MasterProj master_proj = {}) {
        return fit(slave_ts.begin(), slave_ts.end(),
                   master_ts.begin(), master_ts.end(),
                   slave_proj, master_proj);
    }

    // 将单个从设备时间戳映射到主时钟基准（防溢出饱和）
    int64_t transform(int64_t slave_ts) const {
        if (!is_fitted_) {
            throw std::logic_error("LinearClockCalibrator must be fitted before transform");
        }
        const long double dx = detail::safe_signed_diff_ld(slave_ts, anchor_x_) - mean_u_;
        const long double delta_from_anchor_y = mean_v_ + slope_ld_ * dx;
        const int64_t delta_int = detail::saturating_round_to_int64(delta_from_anchor_y);
        return detail::saturating_add_signed(anchor_y_, delta_int);
    }

    bool is_fitted() const noexcept { return is_fitted_; }
    const ClockCalibrationResult& result() const noexcept { return result_; }
    double slope() const noexcept { return result_.slope; }
    double offset_ns() const noexcept { return result_.offset_ns; }

private:
    bool is_fitted_ = false;
    int64_t anchor_x_ = 0;
    int64_t anchor_y_ = 0;
    long double mean_u_ = 0.0L;
    long double mean_v_ = 0.0L;
    long double slope_ld_ = 1.0L;
    ClockCalibrationResult result_{};
};

} // namespace robo_sync
