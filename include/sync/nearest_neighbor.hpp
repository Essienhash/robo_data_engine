#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace robo_sync {

// 1. 通用带时间戳的样本包装器（工程中只存时间戳和索引/轻量数据，避免大对象拷贝）
template <typename T>
struct StampedSample {
    int64_t timestamp_ns; // 统一使用纳秒 (ns)
    T data;
};

// 2. 匹配结果结构体（包含 B04 质量诊断指标）
struct MatchResult {
    bool is_valid = false;          // 是否在容差范围内匹配成功
    size_t matched_index = 0;       // 匹配到的参考序列下标
    int64_t signed_diff_ns = 0;     // 有符号时间差: target_ts - ref_ts (正值代表参考帧更早)，越界时饱和
    int64_t abs_diff_ns = 0;        // 绝对时间差，越界时饱和；完整值见 exact_abs_diff_ns
    uint64_t exact_abs_diff_ns = 0; // 完整无符号绝对差；可表示 INT64_MIN 到 INT64_MAX 的跨度
};

// 3. 批量评估统计指标（用于后续输出算法报告与压测）
struct SyncStats {
    size_t total_queries = 0;
    size_t valid_matches = 0;
    double match_rate = 0.0;
    double mean_abs_error_ms = 0.0; // 仅对有效匹配求均值；无有效匹配时为 0
    // 仅统计有效匹配；排序后取 floor(0.99 * (valid_count - 1)) 的零基索引，无有效匹配时为 0
    double p99_abs_error_ms = 0.0;
};

namespace detail {

template <typename T, typename = void>
struct is_iterator : std::false_type {};

template <typename T>
struct is_iterator<T, std::void_t<typename std::iterator_traits<T>::iterator_category>>
    : std::true_type {};

template <typename It, typename = void>
struct is_random_access_iterator : std::false_type {};

template <typename It>
struct is_random_access_iterator<
    It,
    std::void_t<typename std::iterator_traits<It>::iterator_category>>
    : std::is_base_of<std::random_access_iterator_tag,
                      typename std::iterator_traits<It>::iterator_category> {};

template <typename It>
constexpr bool is_random_access_iterator_v = is_random_access_iterator<It>::value;

template <typename It>
constexpr void require_random_access_iterator() noexcept {
    static_assert(is_random_access_iterator_v<It>,
                  "robo_sync algorithms require random-access iterators to guarantee documented complexity");
}

// 默认时间戳投影：直接返回 int64_t，或读取 StampedSample<T>::timestamp_ns
struct DefaultTimestampProj {
    constexpr int64_t operator()(int64_t ts) const noexcept { return ts; }

    template <typename T>
    constexpr int64_t operator()(const StampedSample<T>& sample) const noexcept {
        return sample.timestamp_ns;
    }
};

template <typename RandomIt, typename Proj>
RandomIt first_index_of_timestamp(RandomIt first, RandomIt last, int64_t timestamp, Proj& proj) {
    return std::lower_bound(first, last, timestamp, [&proj](const auto& elem, int64_t value) {
        return proj(elem) < value;
    });
}

template <typename RandomIt, typename Proj>
bool is_sorted_by_timestamp(RandomIt first, RandomIt last, Proj proj) {
    return std::is_sorted(first, last, [&proj](const auto& lhs, const auto& rhs) {
        return proj(lhs) < proj(rhs);
    });
}

// 无符号安全绝对差计算，避免 target_ts - ref_ts 有符号整数溢出（UB）
inline uint64_t safe_abs_diff(int64_t a, int64_t b) noexcept {
    return (a >= b)
        ? (static_cast<uint64_t>(a) - static_cast<uint64_t>(b))
        : (static_cast<uint64_t>(b) - static_cast<uint64_t>(a));
}

// 构造 MatchResult，安全处理差值溢出到 int64_t 的边界情况（超出范围时饱和截断）
inline MatchResult make_match_result(size_t best_idx,
                                     int64_t target_ts,
                                     int64_t ref_ts,
                                     uint64_t abs_diff,
                                     int64_t tolerance_ns) noexcept {
    MatchResult result;
    result.matched_index = best_idx;
    result.exact_abs_diff_ns = abs_diff;

    constexpr uint64_t kMaxInt64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    result.abs_diff_ns = (abs_diff <= kMaxInt64)
        ? static_cast<int64_t>(abs_diff)
        : std::numeric_limits<int64_t>::max();

    if (target_ts >= ref_ts) {
        result.signed_diff_ns = (abs_diff <= kMaxInt64)
            ? static_cast<int64_t>(abs_diff)
            : std::numeric_limits<int64_t>::max();
    } else {
        if (abs_diff <= kMaxInt64) {
            result.signed_diff_ns = -static_cast<int64_t>(abs_diff);
        } else {
            result.signed_diff_ns = std::numeric_limits<int64_t>::min();
        }
    }

    result.is_valid = (abs_diff <= static_cast<uint64_t>(tolerance_ns));
    return result;
}

inline int64_t validate_tolerance(int64_t tolerance_ns) {
    if (tolerance_ns < 0) {
        throw std::invalid_argument("tolerance_ns must be non-negative");
    }
    return tolerance_ns;
}

} // namespace detail

// ==========================================
// 4. B01 线性最近邻搜索 (O(N)) - 声明
// ==========================================
// 适用于无序参考序列或作为基线对比：
// - 支持精确匹配（abs_diff == 0）提前退出
// - 等距平局策略（Tie-breaking）：严格小于 (<) 更新，保留先出现的较小下标
class LinearNearestNeighborMatcher {
public:
    explicit LinearNearestNeighborMatcher(int64_t tolerance_ns);

    int64_t tolerance_ns() const noexcept { return tolerance_ns_; }

    // 兼容接口：传入时间戳数组
    MatchResult find_closest(const std::vector<int64_t>& ref_timestamps, int64_t target_ts) const;

    // 零拷贝模板接口：支持任意随机访问容器/迭代器与自定义投影（默认支持 int64_t 与 StampedSample<T>）
    template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
    MatchResult find_closest(RandomIt first, RandomIt last, int64_t target_ts, Proj proj = {}) const {
        detail::require_random_access_iterator<RandomIt>();
        if (first == last) {
            return MatchResult{};
        }

        const size_t n = static_cast<size_t>(std::distance(first, last));
        size_t best_idx = 0;
        int64_t best_ref_ts = proj(*first);
        uint64_t best_abs_diff = detail::safe_abs_diff(target_ts, best_ref_ts);

        if (best_abs_diff == 0) {
            return detail::make_match_result(best_idx, target_ts, best_ref_ts, best_abs_diff, tolerance_ns_);
        }

        for (size_t i = 1; i < n; ++i) {
            const int64_t ref_ts = proj(*(first + static_cast<std::ptrdiff_t>(i)));
            const uint64_t current_abs_diff = detail::safe_abs_diff(target_ts, ref_ts);
            if (current_abs_diff < best_abs_diff) {
                best_abs_diff = current_abs_diff;
                best_idx = i;
                best_ref_ts = ref_ts;
                if (best_abs_diff == 0) {
                    break; // 精确匹配，不可能有更小的时间差，提前退出
                }
            }
        }

        return detail::make_match_result(best_idx, target_ts, best_ref_ts, best_abs_diff, tolerance_ns_);
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    MatchResult find_closest(const Container& ref_seq, int64_t target_ts, Proj proj = {}) const {
        return find_closest(ref_seq.begin(), ref_seq.end(), target_ts, proj);
    }

private:
    int64_t tolerance_ns_;
};

// ==========================================
// 5. B02 有序二分最近邻搜索 (O(log N)) & B03 批量双指针 (O(N + Q))
// ==========================================
// 前提：参考序列必须按时间戳非降序排列。
// 等距平局策略（Tie-breaking）：当左右邻居与 target_ts 距离相等时，优先保留较小下标（较早帧），
// 与线性扫描在有序输入下的语义保持严格一致。
class BinarySearchNearestNeighborMatcher {
public:
    explicit BinarySearchNearestNeighborMatcher(int64_t tolerance_ns);

    int64_t tolerance_ns() const noexcept { return tolerance_ns_; }

    // 单次查询 O(log N) - 时间戳数组接口
    MatchResult find_closest(const std::vector<int64_t>& sorted_ref_timestamps, int64_t target_ts) const;

    // 单次查询 O(log N) - 零拷贝迭代器/投影接口。重复平台回查仍是 O(log N)。
    template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
    MatchResult find_closest(RandomIt first, RandomIt last, int64_t target_ts, Proj proj = {}) const {
        detail::require_random_access_iterator<RandomIt>();
        if (first == last) {
            return MatchResult{};
        }

        auto it = std::lower_bound(first, last, target_ts, [&proj](const auto& elem, int64_t val) {
            return proj(elem) < val;
        });

        if (it == first) {
            const int64_t ref_ts = proj(*first);
            return detail::make_match_result(
                0, target_ts, ref_ts, detail::safe_abs_diff(target_ts, ref_ts), tolerance_ns_);
        }

        if (it == last) {
            auto prev_it = std::prev(last);
            const int64_t ref_ts = proj(*prev_it);
            if (prev_it != first && proj(*std::prev(prev_it)) == ref_ts) {
                prev_it = detail::first_index_of_timestamp(first, last, ref_ts, proj);
            }
            const size_t idx = static_cast<size_t>(std::distance(first, prev_it));
            return detail::make_match_result(
                idx, target_ts, ref_ts, detail::safe_abs_diff(target_ts, ref_ts), tolerance_ns_);
        }

        const int64_t right_ts = proj(*it);
        const uint64_t right_diff = detail::safe_abs_diff(target_ts, right_ts);
        if (right_diff == 0) {
            // 注意：若存在多个相同时间戳的精确匹配，std::lower_bound 返回第一个满足 >= target_ts 的位置，
            // 即最小下标，与线性查找语义一致。
            const size_t right_idx = static_cast<size_t>(std::distance(first, it));
            return detail::make_match_result(right_idx, target_ts, right_ts, 0, tolerance_ns_);
        }

        auto prev_it = std::prev(it);
        const int64_t left_ts = proj(*prev_it);
        const uint64_t left_diff = detail::safe_abs_diff(target_ts, left_ts);

        // 仅当严格更小时选择右侧，等距时保留左侧（较小下标）
        if (right_diff < left_diff) {
            const size_t right_idx = static_cast<size_t>(std::distance(first, it));
            return detail::make_match_result(right_idx, target_ts, right_ts, right_diff, tolerance_ns_);
        } else {
            // 若左侧存在连续相同时间戳，回退到该时间戳首次出现的位置，保证与线性查找一致
            if (prev_it != first && proj(*std::prev(prev_it)) == left_ts) {
                prev_it = detail::first_index_of_timestamp(first, it, left_ts, proj);
            }
            const size_t left_idx = static_cast<size_t>(std::distance(first, prev_it));
            return detail::make_match_result(left_idx, target_ts, left_ts, left_diff, tolerance_ns_);
        }
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    MatchResult find_closest(const Container& sorted_ref_seq, int64_t target_ts, Proj proj = {}) const {
        return find_closest(sorted_ref_seq.begin(), sorted_ref_seq.end(), target_ts, proj);
    }

    // 显式校验有序前置条件的入口，线性校验 O(N)，适用于不可信输入或调试路径。
    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    MatchResult find_closest_checked(const Container& ref_seq, int64_t target_ts, Proj proj = {}) const {
        if (!detail::is_sorted_by_timestamp(ref_seq.begin(), ref_seq.end(), proj)) {
            throw std::invalid_argument("reference timestamps must be sorted in nondecreasing order");
        }
        return find_closest(ref_seq, target_ts, proj);
    }

    // 批量双指针扫描 O(N + Q)：两个游标只单调前进，每条参考/查询记录至多访问常数次。
    // 前提：参考序列与查询序列均按时间戳非降序排列。
    // 相等时间戳与等距平局策略与线性查找/二分查找保持一致（保留较小下标）。
    std::vector<MatchResult> match_sorted_batch(
        const std::vector<int64_t>& sorted_ref_timestamps,
        const std::vector<int64_t>& sorted_query_timestamps) const;

    template <typename RefIt, typename QueryIt,
              typename RefProj = detail::DefaultTimestampProj,
              typename QueryProj = detail::DefaultTimestampProj,
              typename = std::enable_if_t<detail::is_iterator<RefIt>::value &&
                                          detail::is_iterator<QueryIt>::value>>
    std::vector<MatchResult> match_sorted_batch(
        RefIt ref_first, RefIt ref_last,
        QueryIt query_first, QueryIt query_last,
        RefProj ref_proj = {}, QueryProj query_proj = {}) const
    {
        detail::require_random_access_iterator<RefIt>();
        detail::require_random_access_iterator<QueryIt>();
        const size_t q_count = static_cast<size_t>(std::distance(query_first, query_last));
        std::vector<MatchResult> results;
        results.resize(q_count);

        if (ref_first == ref_last || q_count == 0) {
            return results;
        }

        const size_t n = static_cast<size_t>(std::distance(ref_first, ref_last));
        size_t ref_idx = 0;
        size_t plateau_start = 0; // 记录当前时间戳首次出现的最小下标

        for (size_t q_idx = 0; q_idx < q_count; ++q_idx) {
            const int64_t target_ts = query_proj(*(query_first + static_cast<std::ptrdiff_t>(q_idx)));

            while (ref_idx + 1 < n) {
                const int64_t curr_ts = ref_proj(*(ref_first + static_cast<std::ptrdiff_t>(ref_idx)));
                const int64_t next_ts = ref_proj(*(ref_first + static_cast<std::ptrdiff_t>(ref_idx + 1)));

                const uint64_t curr_diff = detail::safe_abs_diff(target_ts, curr_ts);
                const uint64_t next_diff = detail::safe_abs_diff(target_ts, next_ts);

                // 当右侧严格更优，或处于相同时间戳平台且当前时间戳仍小于目标时间戳时推进指针
                if (next_diff < curr_diff || (next_ts == curr_ts && curr_ts < target_ts)) {
                    ++ref_idx;
                    if (next_ts > curr_ts) {
                        plateau_start = ref_idx;
                    }
                } else {
                    break;
                }
            }

            const int64_t best_ref_ts = ref_proj(*(ref_first + static_cast<std::ptrdiff_t>(plateau_start)));
            const uint64_t best_diff = detail::safe_abs_diff(target_ts, best_ref_ts);
            results[q_idx] = detail::make_match_result(
                plateau_start, target_ts, best_ref_ts, best_diff, tolerance_ns_);
        }

        return results;
    }

    template <typename RefContainer, typename QueryContainer,
              typename RefProj = detail::DefaultTimestampProj,
              typename QueryProj = detail::DefaultTimestampProj>
    std::vector<MatchResult> match_sorted_batch(
        const RefContainer& sorted_ref_seq,
        const QueryContainer& sorted_query_seq,
        RefProj ref_proj = {}, QueryProj query_proj = {}) const
    {
        return match_sorted_batch(
            sorted_ref_seq.begin(), sorted_ref_seq.end(),
            sorted_query_seq.begin(), sorted_query_seq.end(),
            ref_proj, query_proj);
    }

    // 显式校验参考与查询序列的有序前置条件；校验 O(N + Q)，匹配仍为 O(N + Q)。
    template <typename RefContainer, typename QueryContainer,
              typename RefProj = detail::DefaultTimestampProj,
              typename QueryProj = detail::DefaultTimestampProj>
    std::vector<MatchResult> match_sorted_batch_checked(
        const RefContainer& refs, const QueryContainer& queries,
        RefProj ref_proj = {}, QueryProj query_proj = {}) const
    {
        if (!detail::is_sorted_by_timestamp(refs.begin(), refs.end(), ref_proj)) {
            throw std::invalid_argument("reference timestamps must be sorted in nondecreasing order");
        }
        if (!detail::is_sorted_by_timestamp(queries.begin(), queries.end(), query_proj)) {
            throw std::invalid_argument("query timestamps must be sorted in nondecreasing order");
        }
        return match_sorted_batch(refs.begin(), refs.end(), queries.begin(), queries.end(), ref_proj, query_proj);
    }

private:
    int64_t tolerance_ns_;
};

// ==========================================
// 6. 批量同步统计指标计算
// ==========================================
SyncStats compute_sync_stats(const std::vector<MatchResult>& results);

} // namespace robo_sync
