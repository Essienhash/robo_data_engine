#pragma once

#include "include/sync/nearest_neighbor.hpp"

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace robo_sync {

struct DropGap {
    size_t start_index = 0;       // 发生长间隔的右端样本下标（i-1 到 i 之间的跨度）
    uint64_t interval_ns = 0;     // 该段正向间隔时长 (ns)
    size_t estimated_dropped_frames = 0; // 估算丢失帧数
};

struct TemporalQualityReport {
    size_t total_samples = 0;
    size_t valid_intervals = 0;
    bool is_monotonic = true;
    std::vector<size_t> backward_jump_indices; // t_i < t_{i-1} 的样本下标
    std::vector<size_t> duplicate_indices;     // t_i == t_{i-1} 的样本下标
    double actual_freq_hz = 0.0;
    double mean_interval_ms = 0.0;
    double jitter_std_ms = 0.0; // RMS(interval - expected_period)，不是围绕样本均值的标准差
    double max_jitter_ms = 0.0; // max |interval - expected_period|
    size_t estimated_dropped_frames = 0;
    std::vector<DropGap> drop_gaps;
};

// A01–A04 时间序列质量分析器：
// 单次 O(N) 零拷贝遍历完成单调性/回退/重复检测、实际频率与抖动统计及丢帧估算。
// 回退或重复边界相邻的间隔不计入 valid_intervals 与丢帧统计。
class TemporalQualityAnalyzer {
public:
    TemporalQualityAnalyzer(int64_t expected_period_ns, int64_t drop_tolerance_ns);

    int64_t expected_period_ns() const noexcept { return expected_period_ns_; }
    int64_t drop_tolerance_ns() const noexcept { return drop_tolerance_ns_; }

    template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
    TemporalQualityReport analyze(RandomIt first, RandomIt last, Proj proj = {}) const {
        detail::require_random_access_iterator<RandomIt>();
        TemporalQualityReport report;
        report.total_samples = static_cast<size_t>(std::distance(first, last));
        if (report.total_samples < 2) return report;

        long double interval_sum_ns = 0.0L;
        long double squared_jitter_sum_ns2 = 0.0L;
        long double max_abs_jitter_ns = 0.0L;
        int64_t previous = proj(*first);
        bool previous_interval_contiguous = true;
        for (size_t i = 1; i < report.total_samples; ++i) {
            const int64_t current = proj(*(first + static_cast<std::ptrdiff_t>(i)));
            if (current < previous) {
                report.is_monotonic = false;
                report.backward_jump_indices.push_back(i);
                previous = current;
                previous_interval_contiguous = false;
                continue;
            }
            if (current == previous) {
                report.duplicate_indices.push_back(i);
                previous = current;
                previous_interval_contiguous = false;
                continue;
            }

            // 不跨越重复或回退边界推断间隔；该样本之后的正向间隔可重新进入统计。
            if (!previous_interval_contiguous) {
                previous = current;
                previous_interval_contiguous = true;
                continue;
            }

            const uint64_t interval_ns = detail::safe_abs_diff(current, previous);
            ++report.valid_intervals;
            interval_sum_ns += static_cast<long double>(interval_ns);
            const long double jitter_ns = static_cast<long double>(interval_ns) - expected_period_ns_;
            squared_jitter_sum_ns2 += jitter_ns * jitter_ns;
            const long double abs_jitter_ns = jitter_ns < 0 ? -jitter_ns : jitter_ns;
            if (abs_jitter_ns > max_abs_jitter_ns) max_abs_jitter_ns = abs_jitter_ns;

            const uint64_t threshold = static_cast<uint64_t>(expected_period_ns_) +
                                       static_cast<uint64_t>(drop_tolerance_ns_);
            if (interval_ns > threshold) {
                // 以最近的周期倍数估算丢失帧，避免 16ms（T=10ms）被误算为一整帧丢失。
                const uint64_t period = static_cast<uint64_t>(expected_period_ns_);
                const uint64_t rounded_periods = interval_ns / period +
                    ((interval_ns % period) >= (period + 1) / 2 ? 1 : 0);
                const uint64_t missing = rounded_periods > 0 ? rounded_periods - 1 : 0;
                if (missing > 0) {
                    const size_t missing_size = missing > static_cast<uint64_t>(SIZE_MAX)
                        ? SIZE_MAX : static_cast<size_t>(missing);
                    report.drop_gaps.push_back(DropGap{i, interval_ns, missing_size});
                    if (SIZE_MAX - report.estimated_dropped_frames < missing_size)
                        report.estimated_dropped_frames = SIZE_MAX;
                    else
                        report.estimated_dropped_frames += missing_size;
                }
            }
            previous = current;
            previous_interval_contiguous = true;
        }

        if (report.valid_intervals != 0) {
            const long double mean_ns = interval_sum_ns / report.valid_intervals;
            report.mean_interval_ms = static_cast<double>(mean_ns / 1'000'000.0L);
            report.actual_freq_hz = static_cast<double>(1'000'000'000.0L / mean_ns);
            report.jitter_std_ms = static_cast<double>(
                std::sqrt(squared_jitter_sum_ns2 / report.valid_intervals) / 1'000'000.0L);
            report.max_jitter_ms = static_cast<double>(max_abs_jitter_ns / 1'000'000.0L);
        }
        return report;
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    TemporalQualityReport analyze(const Container& samples, Proj proj = {}) const {
        return analyze(samples.begin(), samples.end(), proj);
    }

private:
    int64_t expected_period_ns_;
    int64_t drop_tolerance_ns_;
};

} // namespace robo_sync
