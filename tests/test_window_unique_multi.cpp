#include "include/sync/multi_stream_matcher.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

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

void test_b05_window_boundaries_and_duplicates() {
    const TimeWindowMatcher matcher;

    // 左右闭区间边界命中 + 重复时间戳全包含
    const std::vector<int64_t> refs = {50, 90, 90, 100, 110, 110, 150};
    const auto win = matcher.find_window(refs, 100, 10, 10); // [90, 110]
    check(win.first == refs.begin() + 1, "B05: left boundary should include first 90");
    check(win.second == refs.begin() + 6, "B05: right boundary should include all 110s");
    check(std::distance(win.first, win.second) == 5, "B05: window should contain 5 elements");

    // 精确边界外不包含
    const auto narrow = matcher.find_window(refs, 100, 9, 9); // [91, 109]
    check(std::distance(narrow.first, narrow.second) == 1, "B05: [91,109] should only contain 100");
    check(*narrow.first == 100, "B05: matched value should be 100");

    // 负偏移抛异常
    check_throws_invalid_arg(
        [&]() { (void)matcher.find_window(refs, 100, -1, 10); },
        "B05: negative left_offset_ns must throw");
    check_throws_invalid_arg(
        [&]() { (void)matcher.find_window(refs, 100, 10, -1); },
        "B05: negative right_offset_ns must throw");
}

void test_b06_one_to_one_conflict_reassignment() {
    const OneToOneBatchMatcher matcher(10);

    // 场景 1: refs={100, 110}, queries={104, 108}, tol=10
    // 各自独立最近邻都会抢 100/110（104->100, 108->110），验证一对一不冲突且总误差最小 (4+2=6)
    {
        const std::vector<int64_t> refs = {100, 110};
        const std::vector<int64_t> queries = {104, 108};
        const auto res = matcher.match(refs, queries);
        check(res.size() == 2, "B06: result size should be 2");
        check(res[0].is_valid && res[0].matched_index == 0 && res[0].abs_diff_ns == 4,
              "B06: query 104 -> ref 100");
        check(res[1].is_valid && res[1].matched_index == 1 && res[1].abs_diff_ns == 2,
              "B06: query 108 -> ref 110");
    }

    // 场景 2: 贪心最近邻冲突重分配 refs={100, 110}, queries={106, 112}, tol=10
    // 若 106 贪心选最近的 110，则 112 只能配 100（超出 tol=10）；
    // 全局最优一对一应重分配为 106->100 (diff=6), 112->110 (diff=2)，匹配数最大化为 2
    {
        const std::vector<int64_t> refs = {100, 110};
        const std::vector<int64_t> queries = {106, 112};
        const auto res = matcher.match(refs, queries);
        check(res.size() == 2, "B06 conflict: result size should be 2");
        check(res[0].is_valid && res[0].matched_index == 0 && res[0].abs_diff_ns == 6,
              "B06 conflict: query 106 reassigned to ref 100");
        check(res[1].is_valid && res[1].matched_index == 1 && res[1].abs_diff_ns == 2,
              "B06 conflict: query 112 matched to ref 110");
    }
}

void test_b07_multi_stream_alignment_and_t11() {
    constexpr int64_t kMs = 1'000'000;
    const MultiStreamSpanMatcher matcher(15 * kMs); // 15ms 容差

    // 1. 构造 30Hz RGB、30Hz Depth（略带 1~2ms 抖动）、100Hz Joint State（每 10ms 一帧）
    std::vector<int64_t> rgb_ts;
    std::vector<int64_t> depth_ts;
    std::vector<int64_t> joint_ts;

    for (int i = 0; i < 10; ++i) {
        const int64_t base_ns = static_cast<int64_t>(i) * 33'333'333LL;
        rgb_ts.push_back(base_ns);
        depth_ts.push_back(base_ns + ((i % 2 == 0) ? 1 * kMs : -1 * kMs));
    }
    // 保证 depth_ts 非降序（第 0 帧为 1ms，其余均递增）
    for (int j = 0; j <= 35; ++j) {
        joint_ts.push_back(static_cast<int64_t>(j) * 10 * kMs);
    }

    const auto matches = matcher.match({rgb_ts, depth_ts, joint_ts});
    check(matches.size() == 10, "B07 30Hz+30Hz+100Hz: should align all 10 RGB/Depth pairs");

    for (size_t k = 0; k < matches.size(); ++k) {
        check(matches[k].indices.size() == 3, "B07: each match must have 3 indices");
        check(matches[k].span_ns <= 15 * static_cast<uint64_t>(kMs),
              "B07: match span must be within 15ms tolerance");
        if (k > 0) {
            for (size_t s = 0; s < 3; ++s) {
                check(matches[k].indices[s] > matches[k - 1].indices[s],
                      "B07: strict no-reuse requires strictly increasing indices");
            }
        }
    }

    // 验证局部最小跨度微调：第 1 组 RGB=33.33ms, Depth=32.33ms，Joint 在 20ms(span=13.33ms) 和 30ms(span=3.33ms) 均满足 15ms 容差，
    // 局部微调应选择更优的 30ms (index=3) 而非 20ms (index=2)
    check(matches[1].indices[2] == 3, "B07: local refinement should pick Joint State at 30ms (idx 3)");

    // 2. T11 故障注入：某一路整体延迟 100ms（超出窗口重叠范围），导致跨度超容差，必须拒绝输出
    const std::vector<int64_t> burst_rgb = {0, 33 * kMs, 66 * kMs};
    const std::vector<int64_t> burst_joint = {0, 10 * kMs, 20 * kMs, 30 * kMs, 40 * kMs, 50 * kMs, 60 * kMs};
    const std::vector<int64_t> delayed_depth = {101 * kMs, 132 * kMs, 167 * kMs};
    const auto t11_matches = matcher.match({burst_rgb, delayed_depth, burst_joint});
    check(t11_matches.empty(), "B07 T11: 100ms stream delay must reject all matches");
}

void test_b07_edge_cases_and_projection() {
    // 校验异常分支
    check_throws_invalid_arg(
        []() { MultiStreamSpanMatcher(-1); },
        "B07: negative tolerance must throw");

    const MultiStreamSpanMatcher matcher(100);
    check_throws_invalid_arg(
        [&]() { (void)matcher.match(std::vector<std::vector<int64_t>>{{1, 2}}); },
        "B07: fewer than 2 streams must throw");
    check_throws_invalid_arg(
        [&]() { (void)matcher.match({{10, 5}, {10, 20}}); },
        "B07: unsorted stream must throw");

    // 空流返回空
    check(matcher.match({{}, {10, 20}}).empty(), "B07: empty stream should yield 0 matches");

    // StampedSample 投影支持
    const std::vector<std::vector<StampedSample<int>>> stamped_streams = {
        {{100, 1}, {200, 2}},
        {{105, 10}, {198, 20}},
        {{102, 100}, {205, 200}},
    };
    const auto stamped_matches = matcher.match(stamped_streams);
    check(stamped_matches.size() == 2, "B07 StampedSample: should match 2 groups");
    check(stamped_matches[0].span_ns == 5, "B07 StampedSample: group 0 span should be 5");
    check(stamped_matches[1].span_ns == 7, "B07 StampedSample: group 1 span should be 7");

    // 极值防溢出验证
    const MultiStreamSpanMatcher zero_tol(0);
    const auto extreme = zero_tol.match({
        {std::numeric_limits<int64_t>::min()},
        {std::numeric_limits<int64_t>::max()}
    });
    check(extreme.empty(), "B07 extreme: INT64_MIN vs INT64_MAX must not overflow to valid");

    // 竞争分组反例：A={0,5}, B={4,6}, tol=10
    // GreedyMinSpan 选择局部最小跨度 (A1,B0) 后耗尽 A，仅输出 1 组；
    // MaxCardinality 取最早有效组 (A0,B0) 与 (A1,B1)，输出最大 2 组。
    const MultiStreamSpanMatcher compete_matcher(10);
    const std::vector<std::vector<int64_t>> compete_streams = {{0, 5}, {4, 6}};
    const auto greedy_compete = compete_matcher.match(compete_streams, MultiStreamObjective::GreedyMinSpan);
    check(greedy_compete.size() == 1 &&
          greedy_compete[0].indices == std::vector<size_t>({1, 0}) &&
          greedy_compete[0].span_ns == 1,
          "B07 GreedyMinSpan picks local min span (A1,B0) and outputs 1 group");

    const auto max_card_compete = compete_matcher.match(compete_streams, MultiStreamObjective::MaxCardinality);
    check(max_card_compete.size() == 2 &&
          max_card_compete[0].indices == std::vector<size_t>({0, 0}) &&
          max_card_compete[0].span_ns == 4 &&
          max_card_compete[1].indices == std::vector<size_t>({1, 1}) &&
          max_card_compete[1].span_ns == 1,
          "B07 MaxCardinality outputs both (A0,B0) and (A1,B1) = 2 groups");
}

} // namespace

int main() {
    test_b05_window_boundaries_and_duplicates();
    test_b06_one_to_one_conflict_reassignment();
    test_b07_multi_stream_alignment_and_t11();
    test_b07_edge_cases_and_projection();

    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
