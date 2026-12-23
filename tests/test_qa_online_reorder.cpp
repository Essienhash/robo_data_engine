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

    // 1. 时间戳停滞 + 容量上限：ForceEmitOldest 策略（不 OOM、按入队序强制弹出最旧帧）
    BoundedReorderBuffer<StampedSample<int>> force_buf(
        50 * kMs, detail::DefaultTimestampProj{}, 3, ReorderOverflowPolicy::ForceEmitOldest);
    std::vector<StampedSample<int>> force_out;
    for (int i = 1; i <= 6; ++i) {
        force_buf.push_and_pop({100 * kMs, i}, force_out);
        check(force_buf.buffered_size() <= 3, "A06 ForceEmitOldest: buffered_size stays <= max_capacity");
    }
    check(force_out.size() == 3 && force_out[0].data == 1 && force_out[1].data == 2 && force_out[2].data == 3,
          "A06 ForceEmitOldest: stagnant timestamps emit oldest frames in FIFO order");
    force_buf.flush(force_out);
    check(force_out.size() == 6 && force_out[3].data == 4 && force_out[4].data == 5 && force_out[5].data == 6,
          "A06 ForceEmitOldest: flush emits remaining 3 frames in FIFO order");

    // 2. 时间戳停滞 + 容量上限：DropNewest 策略（满载后丢弃停滞新帧，收到更大时间戳时推进水位线恢复出队）
    BoundedReorderBuffer<StampedSample<int>> drop_buf(
        50 * kMs, detail::DefaultTimestampProj{}, 3, ReorderOverflowPolicy::DropNewest);
    std::vector<StampedSample<int>> drop_out;
    for (int i = 1; i <= 6; ++i) {
        drop_buf.push_and_pop({100 * kMs, i}, drop_out);
        check(drop_buf.buffered_size() <= 3, "A06 DropNewest: buffered_size stays <= max_capacity");
    }
    check(drop_out.empty() && drop_buf.dropped_overflow_frames() == 3,
          "A06 DropNewest: drops 3 overflow frames on stagnant timestamps");
    // 满载状态下收到时间戳 160ms（watermark=110ms >= 100ms），应先弹出 3 条旧帧，再接纳 160ms 帧而不卡死
    drop_buf.push_and_pop({160 * kMs, 7}, drop_out);
    check(drop_out.size() == 3 && drop_out[0].data == 1 && drop_out[1].data == 2 && drop_out[2].data == 3 &&
          drop_buf.buffered_size() == 1 && drop_buf.dropped_overflow_frames() == 3,
          "A06 DropNewest: larger timestamp advances watermark, drains old frames, and unblocks buffer");
    drop_buf.flush(drop_out);
    check(drop_out.size() == 4 && drop_out[3].timestamp_ns == 160 * kMs && drop_out[3].data == 7,
          "A06 DropNewest: recovered frame 7 is emitted on flush");

    // 3. max_delay_ns == 0 直通单调过滤 & reset() 复用
    BoundedReorderBuffer<int64_t> zero_delay(0);
    std::vector<int64_t> zd_out;
    zero_delay.push_and_pop(10, zd_out);
    zero_delay.push_and_pop(5, zd_out);  // 低于 last_emitted_ts=10 -> 丢弃
    zero_delay.push_and_pop(20, zd_out);
    check(zd_out == std::vector<int64_t>({10, 20}) && zero_delay.dropped_late_frames() == 1 && zero_delay.empty(),
          "A06 max_delay==0: immediately emits monotonic frames and drops out-of-order frames");
    zero_delay.reset();
    check(zero_delay.empty() && zero_delay.dropped_late_frames() == 0 && zero_delay.dropped_overflow_frames() == 0,
          "A06 reset: clears state and counters");
    check(zero_delay.push(1) == std::vector<int64_t>({1}),
          "A06 reset: accepts smaller timestamps cleanly after reset");

    // 4. 晚于 watermark 但 >= last_emitted_ts 的帧仍被保留并保持单调输出
    BoundedReorderBuffer<int64_t> mono_buf(20);
    std::vector<int64_t> mono_out;
    mono_buf.push_and_pop(10, mono_out);
    mono_buf.push_and_pop(100, mono_out); // watermark=80 -> 弹出 10 (last_emitted=10)
    mono_buf.push_and_pop(50, mono_out);  // 10 <= 50 < 80 -> 不破坏单调性，立即输出 50
    mono_buf.flush(mono_out);
    check(mono_out == std::vector<int64_t>({10, 50, 100}) && mono_buf.dropped_late_frames() == 0,
          "A06 online: frame between last_emitted_ts and watermark is retained monotonically");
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
