#include "include/qa/temporal_quality.hpp"

#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace robo_sync;

namespace {
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

void test_regular_100hz() {
    std::vector<int64_t> ts;
    for (int i = 0; i < 101; ++i) ts.push_back(static_cast<int64_t>(i) * 10'000'000);
    const auto r = TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(ts);
    check(r.total_samples == 101 && r.valid_intervals == 100, "T01 sample/interval counts");
    check(near(r.actual_freq_hz, 100.0), "T01 frequency is 100Hz");
    check(near(r.mean_interval_ms, 10.0) && near(r.jitter_std_ms, 0.0), "T01 interval and jitter");
    check(r.estimated_dropped_frames == 0 && r.drop_gaps.empty(), "T01 no drops");
}

void test_backward_duplicate_and_drops() {
    // 10ms sampling; one 20ms gap and one 50ms gap estimate 1+4 drops.
    std::vector<int64_t> ts = {0, 10'000'000, 20'000'000, 40'000'000,
                               50'000'000, 100'000'000, 90'000'000,
                               100'000'000, 100'000'000};
    const auto r = TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(ts);
    check(!r.is_monotonic && r.backward_jump_indices == std::vector<size_t>{6}, "T03 backward index");
    check(r.valid_intervals == 5, "T03 excludes intervals adjacent to backward jump");
    check(r.estimated_dropped_frames == 5 && r.drop_gaps.size() == 2, "T04/T05 estimate five drops");
    check(r.drop_gaps[0].start_index == 3 && r.drop_gaps[0].estimated_dropped_frames == 1,
          "T04 20ms gap estimates one drop");
    check(r.drop_gaps[1].start_index == 5 && r.drop_gaps[1].estimated_dropped_frames == 4,
          "T05 50ms gap estimates four drops");
    check(r.duplicate_indices == std::vector<size_t>{8}, "T06 duplicate index");
}

void test_gap_rounding_and_discontinuity_boundaries() {
    constexpr int64_t ms = 1'000'000;
    const auto analyzer = TemporalQualityAnalyzer(10 * ms, 5 * ms);
    const auto short_gap = analyzer.analyze(std::vector<int64_t>{0, 10 * ms, 26 * ms});
    check(short_gap.estimated_dropped_frames == 1, "16ms gap over tolerance estimates one missing frame");
    const auto exact_gap = analyzer.analyze(std::vector<int64_t>{0, 20 * ms});
    check(exact_gap.estimated_dropped_frames == 1, "20ms gap estimates one missing frame");
    const auto half_tie = analyzer.analyze(std::vector<int64_t>{0, 25 * ms});
    check(half_tie.estimated_dropped_frames == 2, "25ms tie rounds half up to three periods (two dropped frames)");

    // 20->5ms 回退边界及紧随其后的 5->15ms 都不参与间隔、频率和掉帧统计。
    const auto reordered = analyzer.analyze(std::vector<int64_t>{0, 10 * ms, 20 * ms, 5 * ms, 15 * ms});
    check(reordered.backward_jump_indices == std::vector<size_t>{3}, "backward jump exact index");
    check(reordered.valid_intervals == 2, "exclude both intervals touching backward jump");
    check(reordered.estimated_dropped_frames == 0, "reordering creates no estimated drops");
    check(near(reordered.mean_interval_ms, 10.0) && near(reordered.actual_freq_hz, 100.0),
          "reordering does not distort mean frequency");

    const auto jitter = analyzer.analyze(std::vector<int64_t>{0, 9 * ms, 21 * ms});
    check(near(jitter.mean_interval_ms, 10.5), "mean interval for jittered data");
    check(near(jitter.jitter_std_ms, std::sqrt(2.5)), "RMS deviation from expected period");
    check(near(jitter.max_jitter_ms, 2.0), "maximum absolute deviation from expected period");
}

void test_projection_and_small_inputs() {
    const std::vector<StampedSample<int>> samples = {{0, 1}, {10'000'000, 2}, {20'000'000, 3}};
    const auto r = TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(samples);
    check(r.valid_intervals == 2 && near(r.actual_freq_hz, 100.0), "StampedSample timestamp projection");
    check(TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(std::vector<int64_t>{}).total_samples == 0,
          "empty input");
    check(TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(std::vector<int64_t>{1}).valid_intervals == 0,
          "single sample");
}

void test_constructor_validation_and_iterators() {
    auto throws_invalid = [](auto fn) {
        try {
            fn();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
            return false;
        }
    };

    check(throws_invalid([]() { TemporalQualityAnalyzer(0, 0); }),
          "zero expected_period_ns must throw");
    check(throws_invalid([]() { TemporalQualityAnalyzer(-10, 0); }),
          "negative expected_period_ns must throw");
    check(throws_invalid([]() { TemporalQualityAnalyzer(10, -1); }),
          "negative drop_tolerance_ns must throw");

    // 迭代器区间 + std::deque + 自定义结构体投影
    struct CustomSample {
        int64_t ts_ns;
        int seq;
    };
    const std::deque<CustomSample> custom_samples = {
        {0, 0}, {10'000'000, 1}, {20'000'000, 2}, {30'000'000, 3}
    };
    const auto it_report = TemporalQualityAnalyzer(10'000'000, 5'000'000).analyze(
        custom_samples.begin(), custom_samples.end(),
        [](const CustomSample& s) { return s.ts_ns; });
    check(it_report.total_samples == 4 && it_report.valid_intervals == 3 &&
          near(it_report.actual_freq_hz, 100.0) && it_report.estimated_dropped_frames == 0,
          "iterator overload supports std::deque with custom projection");

    // 极值时间戳防溢出验证
    const int64_t min_ts = std::numeric_limits<int64_t>::min();
    const int64_t max_ts = std::numeric_limits<int64_t>::max();
    const auto extreme_report = TemporalQualityAnalyzer(max_ts, 0).analyze(
        std::vector<int64_t>{min_ts, max_ts});
    check(extreme_report.is_monotonic && extreme_report.valid_intervals == 1 &&
          extreme_report.drop_gaps.size() == 1 &&
          extreme_report.drop_gaps[0].interval_ns == std::numeric_limits<uint64_t>::max(),
          "extreme INT64_MIN to INT64_MAX interval preserves full uint64_t span without UB");
}
}

int main() {
    test_regular_100hz();
    test_backward_duplicate_and_drops();
    test_gap_rounding_and_discontinuity_boundaries();
    test_projection_and_small_inputs();
    test_constructor_validation_and_iterators();
    std::cout << "Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
