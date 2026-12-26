#include "include/sync/multi_stream_matcher.hpp"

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

// L1 边界：空流、单帧流、M < 2 抛异常、负容差抛异常、极值时间戳防溢出
void test_l1_boundaries() {
    check_throws_invalid_arg(
        []() { MultiStreamSpanMatcher(-1); },
        "L1: negative tolerance must throw");

    const MultiStreamSpanMatcher matcher(10);
    check_throws_invalid_arg(
        [&]() { (void)matcher.match(std::vector<std::vector<int64_t>>{}); },
        "L1: 0 streams must throw");
    check_throws_invalid_arg(
        [&]() { (void)matcher.match(std::vector<std::vector<int64_t>>{{1, 2}}); },
        "L1: 1 stream (M < 2) must throw");
    check_throws_invalid_arg(
        [&]() { (void)matcher.match({{10, 5}, {10, 20}}); },
        "L1: unsorted stream must throw");

    // 空流
    check(matcher.match({{}, {10, 20}, {15, 25}}).empty(),
          "L1: empty stream yields 0 matches");

    // 单帧流：容差内命中与超容差拒收
    const auto single_hit = matcher.match({{100}, {105}, {108}});
    check(single_hit.size() == 1 &&
          single_hit[0].indices == std::vector<size_t>({0, 0, 0}) &&
          single_hit[0].span_ns == 8,
          "L1: single-frame streams within tolerance should match");

    const auto single_miss = matcher.match({{100}, {105}, {111}});
    check(single_miss.empty(),
          "L1: single-frame streams exceeding tolerance must be rejected");

    // 极值时间戳防溢出
    const int64_t min_ts = std::numeric_limits<int64_t>::min();
    const int64_t max_ts = std::numeric_limits<int64_t>::max();
    const MultiStreamSpanMatcher max_tol(max_ts);
    check(max_tol.match({{min_ts}, {max_ts}}).empty(),
          "L1: INT64_MIN vs INT64_MAX span (UINT64_MAX) exceeds INT64_MAX tolerance without overflow");
    const auto extreme_exact = max_tol.match({{min_ts}, {min_ts}, {min_ts}});
    check(extreme_exact.size() == 1 && extreme_exact[0].span_ns == 0,
          "L1: exact INT64_MIN match has zero span");
}

// L2 正常多路对齐：30Hz + 30Hz + 100Hz，验证 StrictAllAdvance 与 AdvanceMinOnly 及零拷贝投影
void test_l2_normal_multi_stream_alignment() {
    constexpr int64_t kMs = 1'000'000;
    const MultiStreamSpanMatcher matcher(15 * kMs); // 15ms 容差

    std::vector<int64_t> cam_a;   // ~30Hz
    std::vector<int64_t> cam_b;   // ~30Hz (含 ±2ms 抖动)
    std::vector<int64_t> joint;   // 100Hz
    for (int i = 0; i < 12; ++i) {
        const int64_t t = static_cast<int64_t>(i) * 33'333'333LL;
        cam_a.push_back(t);
        cam_b.push_back(t + ((i % 2 == 0) ? 2 * kMs : -2 * kMs));
    }
    for (int j = 0; j <= 40; ++j) {
        joint.push_back(static_cast<int64_t>(j) * 10 * kMs);
    }

    const auto strict_matches = matcher.match({cam_a, cam_b, joint}, ConsumePolicy::StrictAllAdvance);
    check(strict_matches.size() == 12, "L2: 30Hz+30Hz+100Hz should align all 12 groups");
    for (size_t k = 0; k < strict_matches.size(); ++k) {
        check(strict_matches[k].indices.size() == 3, "L2: match indices length == 3");
        check(strict_matches[k].span_ns <= 15 * static_cast<uint64_t>(kMs),
              "L2: match span_ns <= tolerance_ns");
        if (k > 0) {
            for (size_t s = 0; s < 3; ++s) {
                check(strict_matches[k].indices[s] > strict_matches[k - 1].indices[s],
                      "L2 StrictAllAdvance: no frame reuse (strictly increasing indices)");
            }
        }
    }

    // 验证 AdvanceMinOnly 消费策略：慢流单帧可被快流相邻帧继续复用
    const std::vector<int64_t> fast = {0, 6 * kMs};
    const std::vector<int64_t> slow = {2 * kMs};
    const auto strict_reuse = matcher.match({fast, slow}, ConsumePolicy::StrictAllAdvance);
    const auto min_only = matcher.match({fast, slow}, ConsumePolicy::AdvanceMinOnly);
    check(strict_reuse.size() == 1, "L2: StrictAllAdvance consumes slow frame once");
    check(min_only.size() == 2 &&
          min_only[0].indices == std::vector<size_t>({0, 0}) &&
          min_only[1].indices == std::vector<size_t>({1, 0}),
          "L2: AdvanceMinOnly advances only min-ts stream so slow frame can match twice");

    // 零拷贝 StampedSample 默认投影
    const std::vector<std::vector<StampedSample<int>>> stamped = {
        {{0, 1}, {33 * kMs, 2}},
        {{1 * kMs, 10}, {34 * kMs, 20}},
        {{0, 100}, {10 * kMs, 101}, {20 * kMs, 102}, {30 * kMs, 103}, {40 * kMs, 104}}
    };
    const auto proj_matches = matcher.match(stamped, ConsumePolicy::StrictAllAdvance);
    check(proj_matches.size() == 2 && proj_matches[0].span_ns == 1 * static_cast<uint64_t>(kMs) &&
          proj_matches[1].indices[2] == 3,
          "L2: DefaultTimestampProj supports StampedSample zero-copy alignment");

    // 竞争分组反例：A={0,5}, B={4,6}, tol=10
    const MultiStreamSpanMatcher compete_matcher(10);
    const std::vector<std::vector<int64_t>> compete_streams = {{0, 5}, {4, 6}};
    const auto greedy_compete = compete_matcher.match(compete_streams, MultiStreamObjective::GreedyMinSpan);
    const auto max_card_compete = compete_matcher.match(compete_streams, MultiStreamObjective::MaxCardinality);
    check(greedy_compete.size() == 1 && greedy_compete[0].indices == std::vector<size_t>({1, 0}),
          "L2: GreedyMinSpan outputs 1 group (A1,B0) on competing pair");
    check(max_card_compete.size() == 2 &&
          max_card_compete[0].indices == std::vector<size_t>({0, 0}) &&
          max_card_compete[1].indices == std::vector<size_t>({1, 1}),
          "L2: MaxCardinality outputs 2 groups (A0,B0) and (A1,B1)");

    // 3 路并列最小时间戳回归：cam=100ms，imu 与 gt 同时落在 90ms/95ms/100ms（tol=10ms）
    // GreedyMinSpan 必须同时推进并列最早的 imu 与 gt，跳出 10ms 平台并命中 0ms 三元组
    const std::vector<int64_t> cam_tie = {100 * kMs};
    const std::vector<int64_t> imu_tie = {90 * kMs, 95 * kMs, 100 * kMs};
    const std::vector<int64_t> gt_tie = {90 * kMs, 95 * kMs, 100 * kMs};
    const MultiStreamSpanMatcher tie_matcher(10 * kMs);
    const auto tie_greedy = tie_matcher.match(
        {cam_tie, imu_tie, gt_tie}, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::GreedyMinSpan);
    const auto tie_maxcard = tie_matcher.match(
        {cam_tie, imu_tie, gt_tie}, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::MaxCardinality);
    check(tie_greedy.size() == 1 && tie_greedy[0].span_ns == 0 &&
          tie_greedy[0].indices == std::vector<size_t>({0, 2, 2}),
          "L2: GreedyMinSpan escapes tied min_ts plateau across 3 streams to find 0ms triple");
    check(tie_maxcard.size() == 1 && tie_maxcard[0].span_ns == static_cast<uint64_t>(10 * kMs) &&
          tie_maxcard[0].indices == std::vector<size_t>({0, 0, 0}),
          "L2: MaxCardinality keeps earliest admissible triple (10ms span)");
}

// L3 故障注入（T11 多路整体不同步）：注入 +80ms 时钟偏移（容差 20ms），输出必须为空
void test_l3_fault_injection_t11_clock_offset() {
    constexpr int64_t kMs = 1'000'000;
    const MultiStreamSpanMatcher matcher(20 * kMs); // 20ms 容差

    // 构造 3 路 30Hz/100Hz 窗口，给第 2 路注入 +80ms 整体偏移（最小跨度 80ms - 40ms = 40ms > 20ms）
    const std::vector<int64_t> rgb = {0, 33 * kMs};
    const std::vector<int64_t> joint = {0, 10 * kMs, 20 * kMs, 30 * kMs, 40 * kMs};
    const std::vector<int64_t> depth_offset_80ms = {80 * kMs, 113 * kMs};

    const auto matches = matcher.match({rgb, depth_offset_80ms, joint}, ConsumePolicy::StrictAllAdvance);
    check(matches.empty(), "L3 T11: +80ms clock offset with 20ms tolerance must reject 100% of dirty groups");
}

} // namespace

int main() {
    test_l1_boundaries();
    test_l2_normal_multi_stream_alignment();
    test_l3_fault_injection_t11_clock_offset();

    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
