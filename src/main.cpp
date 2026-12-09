#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "include/sync/nearest_neighbor.hpp"

using namespace robo_sync;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "Test failed: " << msg << std::endl;
        std::abort();
    }
}

bool results_equal(const MatchResult& a, const MatchResult& b) {
    return a.is_valid == b.is_valid &&
           a.matched_index == b.matched_index &&
           a.signed_diff_ns == b.signed_diff_ns &&
           a.abs_diff_ns == b.abs_diff_ns &&
           a.exact_abs_diff_ns == b.exact_abs_diff_ns;
}

void test_boundary_and_validation() {
    // 1. 负容差校验
    bool threw_linear = false;
    try {
        LinearNearestNeighborMatcher bad(-1);
    } catch (const std::invalid_argument&) {
        threw_linear = true;
    }
    require(threw_linear, "linear negative tolerance should throw");

    bool threw_binary = false;
    try {
        BinarySearchNearestNeighborMatcher bad(-100);
    } catch (const std::invalid_argument&) {
        threw_binary = true;
    }
    require(threw_binary, "binary negative tolerance should throw");

    // 2. 空输入与极值边界 (INT64_MIN / INT64_MAX 无 UB 溢出)
    LinearNearestNeighborMatcher linear(50'000'000);
    BinarySearchNearestNeighborMatcher binary(50'000'000);

    std::vector<int64_t> empty_ref;
    require(!linear.find_closest(empty_ref, 100).is_valid, "empty linear should be invalid");
    require(!binary.find_closest(empty_ref, 100).is_valid, "empty binary should be invalid");
    require(binary.match_sorted_batch(empty_ref, std::vector<int64_t>{100, 200}).size() == 2,
            "empty batch size mismatch");

    std::vector<int64_t> extreme_ref = {
        std::numeric_limits<int64_t>::min(),
        0,
        std::numeric_limits<int64_t>::max()
    };
    const int64_t max_ts = std::numeric_limits<int64_t>::max();
    const int64_t min_ts = std::numeric_limits<int64_t>::min();

    // 查询 max_ts 匹配 index 2；查询 min_ts 匹配 index 0
    MatchResult r_max_lin = linear.find_closest(extreme_ref, max_ts);
    MatchResult r_max_bin = binary.find_closest(extreme_ref, max_ts);
    require(r_max_lin.is_valid && r_max_lin.matched_index == 2 && r_max_lin.abs_diff_ns == 0,
            "extreme max_ts match failed");
    require(results_equal(r_max_lin, r_max_bin), "extreme max_ts linear vs binary mismatch");

    // 单个极值参考帧与相反极值查询（验证无符号差值与饱和截断不触发 UB）
    std::vector<int64_t> only_min = {min_ts};
    MatchResult r_overflow = linear.find_closest(only_min, max_ts);
    require(!r_overflow.is_valid, "overflow case should be invalid");
    require(r_overflow.abs_diff_ns == max_ts, "overflow abs_diff_ns should saturate to INT64_MAX");
    require(r_overflow.signed_diff_ns == max_ts, "overflow signed_diff_ns should saturate to INT64_MAX");
    require(r_overflow.exact_abs_diff_ns == std::numeric_limits<uint64_t>::max(),
            "overflow exact_abs_diff_ns should preserve full UINT64_MAX span");

    // 3. 重复时间戳与等距平局（Tie-breaking）一致性验证
    std::vector<int64_t> tie_ref = {10, 10, 20, 30, 30};
    std::vector<int64_t> tie_queries = {5, 10, 15, 25, 30, 35};
    auto batch_res = binary.match_sorted_batch(tie_ref, tie_queries);
    require(batch_res.size() == tie_queries.size(), "tie batch size mismatch");
    for (size_t i = 0; i < tie_queries.size(); ++i) {
        auto lin_r = linear.find_closest(tie_ref, tie_queries[i]);
        auto bin_r = binary.find_closest(tie_ref, tie_queries[i]);
        require(results_equal(lin_r, bin_r), "tie linear vs binary mismatch");
        require(results_equal(lin_r, batch_res[i]), "tie linear vs batch mismatch");
    }
    // 15 与 10/20 等距，应保留较小下标 0；25 与 20/30 等距，应保留较小下标 2
    require(batch_res[2].matched_index == 0, "tie-breaking at 15 should pick index 0");
    require(batch_res[3].matched_index == 2, "tie-breaking at 25 should pick index 2");
}

void run_benchmark() {
    constexpr size_t kRefSize = 20'000;
    constexpr size_t kQuerySize = 10'000;
    constexpr int64_t kToleranceNs = 5'000'000; // 5 ms

    std::vector<StampedSample<int>> ref_seq;
    ref_seq.reserve(kRefSize);
    for (size_t i = 0; i < kRefSize; ++i) {
        ref_seq.push_back({static_cast<int64_t>(i) * 10'000'000LL, static_cast<int>(i)});
    }

    std::vector<int64_t> queries;
    queries.reserve(kQuerySize);
    for (size_t i = 0; i < kQuerySize; ++i) {
        queries.push_back(static_cast<int64_t>(i) * 20'000'000LL + 3'000'000LL);
    }

    LinearNearestNeighborMatcher linear(kToleranceNs);
    BinarySearchNearestNeighborMatcher binary(kToleranceNs);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<MatchResult> res_b01;
    res_b01.reserve(kQuerySize);
    for (int64_t q : queries) {
        res_b01.push_back(linear.find_closest(ref_seq, q));
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<MatchResult> res_b02;
    res_b02.reserve(kQuerySize);
    for (int64_t q : queries) {
        res_b02.push_back(binary.find_closest(ref_seq, q));
    }
    auto t2 = std::chrono::steady_clock::now();

    std::vector<MatchResult> res_b03 = binary.match_sorted_batch(ref_seq, queries);
    auto t3 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < kQuerySize; ++i) {
        require(results_equal(res_b01[i], res_b02[i]), "B01 vs B02 mismatch");
        require(results_equal(res_b01[i], res_b03[i]), "B01 vs B03 mismatch");
    }

    auto us = [](auto start, auto end) {
        return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    };

    std::cout << "\n=== 性能对比 (N=" << kRefSize << ", Q=" << kQuerySize << ", 零拷贝 StampedSample) ===" << std::endl;
    std::cout << "B01 Linear O(Q*N)       : " << us(t0, t1) << " us" << std::endl;
    std::cout << "B02 Binary O(Q*logN)    : " << us(t1, t2) << " us" << std::endl;
    std::cout << "B03 Two-Pointer O(N+Q)  : " << us(t2, t3) << " us" << std::endl;
}

} // namespace

int main() {
    test_boundary_and_validation();

    // 1. 构造无序参考序列（直接使用 StampedSample<int>，无需额外拷贝时间戳数组）
    std::vector<StampedSample<int>> ref_seq = {
        {300'000'000, 1},
        {100'000'000, 2},
        {500'000'000, 3},
        {200'000'000, 4},
        {400'000'000, 5}
    };

    const int64_t tolerance_ns = 50'000'000; // 50 ms
    LinearNearestNeighborMatcher linear_matcher(tolerance_ns);
    BinarySearchNearestNeighborMatcher binary_matcher(tolerance_ns);

    std::vector<int64_t> query_ts = {110'000'000, 210'000'000, 460'000'000, 600'000'000};

    std::cout << "=== B01 线性最近邻搜索测试 (无序输入, 零拷贝) ===" << std::endl;
    for (int64_t ts : query_ts) {
        MatchResult res = linear_matcher.find_closest(ref_seq, ts);
        std::cout << "Query TS: " << ts
                  << " | Matched Idx: " << res.matched_index
                  << " | Diff(ns): " << res.signed_diff_ns
                  << " | Valid: " << (res.is_valid ? "Yes" : "No") << std::endl;
    }

    // 2. 对参考序列按时间戳排序，验证 B02 二分查找 & B03 批量双指针
    std::sort(ref_seq.begin(), ref_seq.end(),
              [](const auto& a, const auto& b) { return a.timestamp_ns < b.timestamp_ns; });

    auto batch_results = binary_matcher.match_sorted_batch(ref_seq, query_ts);
    SyncStats stats = compute_sync_stats(batch_results);

    std::cout << "\n=== B02/B03 有序批量同步统计 ===" << std::endl;
    std::cout << std::fixed << std::setprecision(2)
              << "Total: " << stats.total_queries
              << " | Valid: " << stats.valid_matches
              << " | Match Rate: " << (stats.match_rate * 100.0) << "%"
              << " | Mean Err(ms): " << stats.mean_abs_error_ms
              << " | P99 Err(ms): " << stats.p99_abs_error_ms << std::endl;

    run_benchmark();
    return 0;
}
