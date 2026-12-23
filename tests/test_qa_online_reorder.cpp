#include "include/qa/reorder_buffer.hpp"
#include "include/qa/sliding_window_stats.hpp"
#include "include/qa/temporal_quality.hpp"
#include "include/sync/multi_stream_matcher.hpp"
#include "include/sync/nearest_neighbor.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace robo_sync;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

bool near(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) < eps;
}

template <typename Fn>
void check_throws_invalid_arg(Fn&& fn, const std::string& message) {
    ++checks;
    try {
        fn();
        ++failures;
        std::cerr << "FAIL (expected std::invalid_argument): " << message << '\n';
    } catch (const std::invalid_argument&) {
    } catch (...) {
        ++failures;
        std::cerr << "FAIL (unexpected exception type): " << message << '\n';
    }
}

void test_a05_sliding_window_stats() {
    constexpr uint64_t kMs = 1'000'000ULL;

    check_throws_invalid_arg(
        []() { SlidingWindowStats bad(0); },
        "A05: window_capacity == 0 must throw");

    SlidingWindowStats win(4);
    check(win.capacity() == 4 && win.empty() && !win.full() && win.size() == 0,
          "A05: initial empty state");
    check(near(win.local_mean_interval_ms(), 0.0) &&
          near(win.local_freq_hz(), 0.0) &&
          near(win.local_drop_rate(), 0.0),
          "A05: empty metrics are zero");

    // 写入 4 条 100Hz (10ms) 无丢帧样本，窗口填满
    for (int i = 0; i < 4; ++i) {
        win.push_interval(10 * kMs, false);
    }
    check(win.full() && win.size() == 4 && win.dropped_count() == 0,
          "A05: full window after 4 pushes");
    check(near(win.local_mean_interval_ms(), 10.0) &&
          near(win.local_freq_hz(), 100.0) &&
          near(win.local_drop_rate(), 0.0),
          "A05: steady 100Hz metrics");

    // 写入 4 条 50Hz (20ms) 且 50% 丢帧样本，完全覆盖旧窗口
    win.push_interval(20 * kMs, true);
    win.push_interval(20 * kMs, false);
    win.push_interval(20 * kMs, true);
    win.push_interval(20 * kMs, false);

    const auto snap = win.snapshot();
    check(snap.sample_count == 4 && snap.dropped_count == 2,
          "A05: ring overwrite deducts oldest entries accurately");
    check(near(snap.local_mean_interval_ms, 20.0) &&
          near(snap.local_freq_hz, 50.0) &&
          near(snap.local_drop_rate, 0.5),
          "A05: transitioned to 50Hz with 50% drop rate");

    // 0 间隔边界：不应产生 inf / NaN
    win.reset();
    check(win.empty() && win.size() == 0 && win.dropped_count() == 0, "A05: reset clears state");
    win.push_interval(0, false);
    check(near(win.local_mean_interval_ms(), 0.0) && near(win.local_freq_hz(), 0.0),
          "A05: zero interval yields 0Hz without NaN/inf");

    // 128 位累加器防溢出验证：连续写入 3 个 UINT64_MAX 后再覆盖回正常值
    SlidingWindowStats big_win(2);
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    big_win.push_interval(umax, false);
    big_win.push_interval(umax, true);
    big_win.push_interval(10 * kMs, false);
    big_win.push_interval(10 * kMs, false);
    check(near(big_win.local_mean_interval_ms(), 10.0) &&
          near(big_win.local_freq_hz(), 100.0) &&
          near(big_win.local_drop_rate(), 0.0),
          "A05: 128-bit accumulator handles UINT64_MAX carry and borrow cleanly");
}

void test_a06_offline_stable_sort() {
    std::vector<StampedSample<int>> samples = {
        {30, 1}, {10, 2}, {20, 3}, {10, 4}, {20, 5}, {10, 6}
    };
    sort_by_timestamp_stable(samples);

    check(samples.size() == 6, "A06 offline: size preserved");
    check(samples[0].timestamp_ns == 10 && samples[0].data == 2 &&
          samples[1].timestamp_ns == 10 && samples[1].data == 4 &&
          samples[2].timestamp_ns == 10 && samples[2].data == 6 &&
          samples[3].timestamp_ns == 20 && samples[3].data == 3 &&
          samples[4].timestamp_ns == 20 && samples[4].data == 5 &&
          samples[5].timestamp_ns == 30 && samples[5].data == 1,
          "A06 offline: stable sort preserves arrival order for equal timestamps");

    // 自定义结构体 + 迭代器区间
    struct Packet {
        int64_t ts;
        int id;
    };
    std::vector<Packet> packets = {{50, 1}, {20, 2}, {20, 3}, {10, 4}};
    sort_by_timestamp_stable(packets.begin(), packets.end(), [](const Packet& p) { return p.ts; });
    check(packets[0].id == 4 && packets[1].id == 2 && packets[2].id == 3 && packets[3].id == 1,
          "A06 offline: iterator overload with custom projection");
}

void test_a06_bounded_reorder_buffer() {
    constexpr int64_t kMs = 1'000'000;

    check_throws_invalid_arg(
        []() { BoundedReorderBuffer<int64_t> bad(-1); },
        "A06 online: negative max_delay_ns must throw");

    BoundedReorderBuffer<StampedSample<int>> buf(20 * kMs);
    std::vector<StampedSample<int>> output;

    // 乱序到达（最大乱序跨度 15ms <= 20ms），含同时间戳 (20ms) 稳定性验证
    const std::vector<StampedSample<int>> incoming = {
        {20 * kMs, 1},
        {10 * kMs, 2},
        {20 * kMs, 3},
        {30 * kMs, 4}, // watermark = 10ms -> 应弹出 10ms
        {25 * kMs, 5},
        {50 * kMs, 6}, // watermark = 30ms -> 应弹出 20(1), 20(3), 25(5), 30(4)
        {5 * kMs, 99}  // 迟到帧 (< last_emitted_ts = 30ms) -> 丢弃并计数
    };

    for (const auto& item : incoming) {
        buf.push_and_pop(item, output);
    }
    check(buf.dropped_late_frames() == 1, "A06 online: late frame behind last_emitted_ts is dropped and counted");
    check(buf.buffered_size() == 1, "A06 online: 50ms frame remains buffered until flush");

    buf.flush(output);
    check(buf.empty(), "A06 online: buffer is empty after flush");
    check(output.size() == 6, "A06 online: 6 non-late frames emitted in total");
    check(output[0].timestamp_ns == 10 * kMs && output[0].data == 2 &&
          output[1].timestamp_ns == 20 * kMs && output[1].data == 1 &&
          output[2].timestamp_ns == 20 * kMs && output[2].data == 3 &&
          output[3].timestamp_ns == 25 * kMs && output[3].data == 5 &&
          output[4].timestamp_ns == 30 * kMs && output[4].data == 4 &&
          output[5].timestamp_ns == 50 * kMs && output[5].data == 6,
          "A06 online: emitted stream is nondecreasing and preserves equal-timestamp arrival order");

    // 极值水位线防下溢验证
    BoundedReorderBuffer<int64_t> min_buf(100);
    const auto r_min = min_buf.push(std::numeric_limits<int64_t>::min());
    check(r_min.size() == 1 && r_min[0] == std::numeric_limits<int64_t>::min(),
          "A06 online: INT64_MIN watermark saturates safely without underflow");
}

void test_end_to_end_detect_reorder_sync_pipeline() {
    constexpr int64_t kMs = 1'000'000;

    // 构造乱序 IMU 流与正常有序相机流
    std::vector<StampedSample<int>> imu_stream = {
        {0, 0}, {20 * kMs, 2}, {10 * kMs, 1}, {30 * kMs, 3}, {40 * kMs, 4}
    };
    const std::vector<StampedSample<int>> cam_stream = {
        {1 * kMs, 100}, {21 * kMs, 101}, {39 * kMs, 102}
    };

    // 1. 质检阶段（A01–A04）：检出乱序
    TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto before_report = qa.analyze(imu_stream);
    check(!before_report.is_monotonic && before_report.backward_jump_indices == std::vector<size_t>{2},
          "E2E: QA detects backward jump before reorder");

    // 2. 重排阶段（A06）：离线稳定重排恢复有序
    sort_by_timestamp_stable(imu_stream);
    const auto after_report = qa.analyze(imu_stream);
    check(after_report.is_monotonic && near(after_report.actual_freq_hz, 100.0) &&
          after_report.estimated_dropped_frames == 0,
          "E2E: QA confirms 100Hz monotonic stream after reorder");

    // 3. 同步阶段（B02 checked + B07）：安全喂给下游有序同步器
    BinarySearchNearestNeighborMatcher nn(5 * kMs);
    const auto m = nn.find_closest_checked(imu_stream, 21 * kMs);
    check(m.is_valid && m.matched_index == 2 && m.abs_diff_ns == 1 * kMs,
          "E2E: B02 checked matcher succeeds on reordered stream");

    MultiStreamSpanMatcher multi(5 * kMs);
    const auto synced = multi.match(std::vector<std::vector<StampedSample<int>>>{imu_stream, cam_stream});
    check(synced.size() == 3 && synced[0].span_ns == 1 * static_cast<uint64_t>(kMs) &&
          synced[1].span_ns == 1 * static_cast<uint64_t>(kMs) &&
          synced[2].span_ns == 1 * static_cast<uint64_t>(kMs),
          "E2E: B07 multi-stream matcher aligns all 3 frames cleanly");
}

} // namespace

int main() {
    test_a05_sliding_window_stats();
    test_a06_offline_stable_sort();
    test_a06_bounded_reorder_buffer();
    test_end_to_end_detect_reorder_sync_pipeline();

    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
