#pragma once

#include "include/sync/nearest_neighbor.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace robo_sync {

namespace detail {
int64_t saturating_sub_nonnegative(int64_t value, int64_t offset) noexcept;
int64_t saturating_add_nonnegative(int64_t value, int64_t offset) noexcept;
}

// B05: inclusive timestamp window. The returned pair is a zero-copy [begin, end) view.
class TimeWindowMatcher {
public:
    template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
    std::pair<RandomIt, RandomIt> find_window(
        RandomIt first, RandomIt last, int64_t target_ts,
        int64_t left_offset_ns, int64_t right_offset_ns, Proj proj = {}) const
    {
        detail::require_random_access_iterator<RandomIt>();
        validate_offsets(left_offset_ns, right_offset_ns);
        const int64_t min_ts = detail::saturating_sub_nonnegative(target_ts, left_offset_ns);
        const int64_t max_ts = detail::saturating_add_nonnegative(target_ts, right_offset_ns);
        const auto win_begin = std::lower_bound(first, last, min_ts,
            [&proj](const auto& elem, int64_t value) { return proj(elem) < value; });
        const auto win_end = std::upper_bound(win_begin, last, max_ts,
            [&proj](int64_t value, const auto& elem) { return value < proj(elem); });
        return {win_begin, win_end};
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    auto find_window(const Container& refs, int64_t target_ts,
                     int64_t left_offset_ns, int64_t right_offset_ns, Proj proj = {}) const
    {
        return find_window(refs.begin(), refs.end(), target_ts,
                           left_offset_ns, right_offset_ns, proj);
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj,
              std::enable_if_t<!std::is_lvalue_reference<Container>::value, int> = 0>
    auto find_window(Container&&, int64_t, int64_t, int64_t, Proj = {}) const = delete;

    template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
    std::pair<RandomIt, RandomIt> find_window_checked(
        RandomIt first, RandomIt last, int64_t target_ts,
        int64_t left_offset_ns, int64_t right_offset_ns, Proj proj = {}) const
    {
        if (!detail::is_sorted_by_timestamp(first, last, proj)) {
            throw std::invalid_argument("reference timestamps must be sorted in nondecreasing order");
        }
        return find_window(first, last, target_ts, left_offset_ns, right_offset_ns, proj);
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    auto find_window_checked(const Container& refs, int64_t target_ts,
                             int64_t left_offset_ns, int64_t right_offset_ns, Proj proj = {}) const
    {
        return find_window_checked(refs.begin(), refs.end(), target_ts,
                                   left_offset_ns, right_offset_ns, proj);
    }

    template <typename Container, typename Proj = detail::DefaultTimestampProj,
              std::enable_if_t<!std::is_lvalue_reference<Container>::value, int> = 0>
    auto find_window_checked(Container&&, int64_t, int64_t, int64_t, Proj = {}) const = delete;

    template <typename Container, typename Proj = detail::DefaultTimestampProj>
    auto find_window_copy(const Container& refs, int64_t target_ts,
                          int64_t left_offset_ns, int64_t right_offset_ns, Proj proj = {}) const
        -> std::vector<typename Container::value_type>
    {
        const auto window = find_window(refs, target_ts, left_offset_ns, right_offset_ns, proj);
        return {window.first, window.second};
    }

private:
    static void validate_offsets(int64_t left_offset_ns, int64_t right_offset_ns) {
        if (left_offset_ns < 0 || right_offset_ns < 0) {
            throw std::invalid_argument("window offsets must be non-negative");
        }
    }
};
// B06 OneToOneBatchMatcher：
// 前置条件与运行语义：
// - refs 与 queries 都必须按时间戳非降序排列；match 会检查顺序，乱序时抛出 std::invalid_argument。
// - 两个容器必须提供随机访问迭代器，否则编译期报错；tolerance_ns 必须非负，否则构造时抛出 std::invalid_argument。
// - 仅精确无符号绝对差 safe_abs_diff(query_ts, ref_ts) <= tolerance_ns（即未饱和的 exact_abs_diff_ns）的候选对可参与匹配；每个 query 和 ref 下标最多使用一次。
// - 优化目标按字典序排列：先最大化匹配数量，再最小化所有匹配的绝对误差总和。
// 全局最优性依赖以下模型：单一有序时间轴、代价为 |query_ts - ref_ts|、两侧使用相同的对称容差。
// 在该一维绝对误差模型中，交叉匹配可去交叉且不会增加代价，因此存在保序最优解（Monge 性质）。
// 非对称窗口、任意配对权重或非绝对误差代价不在保证范围内；这些场景需要通用指派算法。
// 平局策略：匹配数和误差总和均相同时，确定性地选择先生成的 DP 状态，倾向较早的 query 和较小的 ref 下标。
// 复杂度：候选枚举 O(N + Q + K)，总时间 O(N + Q + K log N)；活动 DP 状态按候选连通分量释放。
// 单个稠密连通分量仍可能有 O(K) 状态（最坏 K 可接近 N×Q）；Fenwick 存储为 O(N)，输出为 O(Q)。

class OneToOneBatchMatcher {
public:
    explicit OneToOneBatchMatcher(int64_t tolerance_ns);
    int64_t tolerance_ns() const noexcept { return tolerance_ns_; }

    // 返回长度等于 queries.size() 的结果；未分配的 query 对应 is_valid == false。
    // 排序、迭代器类别、容差及全局最优保证边界见本类说明。
    template <typename RefContainer, typename QueryContainer,
              typename RefProj = detail::DefaultTimestampProj,
              typename QueryProj = detail::DefaultTimestampProj>
    std::vector<MatchResult> match(const RefContainer& refs, const QueryContainer& queries,
                                   RefProj ref_proj = {}, QueryProj query_proj = {}) const
    {
        using RefIterator = decltype(refs.begin());
        using QueryIterator = decltype(queries.begin());
        detail::require_random_access_iterator<RefIterator>();
        detail::require_random_access_iterator<QueryIterator>();

        const size_t ref_count = static_cast<size_t>(std::distance(refs.begin(), refs.end()));
        const size_t query_count = static_cast<size_t>(std::distance(queries.begin(), queries.end()));
        if (!detail::is_sorted_by_timestamp(refs.begin(), refs.end(), ref_proj) ||
            !detail::is_sorted_by_timestamp(queries.begin(), queries.end(), query_proj)) {
            throw std::invalid_argument("refs and queries must be sorted in nondecreasing order");
        }

        std::vector<MatchResult> results(query_count);
        if (ref_count == 0 || query_count == 0) return results;

        struct Cost {
            uint64_t high = 0;
            uint64_t low = 0;
        };
        struct State {
            size_t count = 0;
            Cost cost{};
            size_t parent = 0;
            size_t query_index = 0;
            size_t ref_index = 0;
            uint64_t diff = 0;
        };
        const auto add_cost = [](Cost lhs, uint64_t rhs) {
            const uint64_t old_low = lhs.low;
            lhs.low += rhs;
            if (lhs.low < old_low) ++lhs.high;
            return lhs;
        };
        const auto less_cost = [](Cost lhs, Cost rhs) {
            return lhs.high < rhs.high || (lhs.high == rhs.high && lhs.low < rhs.low);
        };

        struct FenwickNode {
            size_t state = 0;
            size_t gen = 0;
        };
        std::deque<State> states(1); // state 0 is the empty assignment
        std::vector<FenwickNode> fenwick(ref_count + 1);
        size_t current_gen = 1;
        const auto better = [&states, &less_cost](size_t lhs, size_t rhs) {
            if (states[lhs].count != states[rhs].count) return states[lhs].count > states[rhs].count ? lhs : rhs;
            if (less_cost(states[lhs].cost, states[rhs].cost)) return lhs;
            if (less_cost(states[rhs].cost, states[lhs].cost)) return rhs;
            return lhs < rhs ? lhs : rhs;
        };
        const auto query_tree = [&fenwick, &better, &current_gen](size_t exclusive_local_ref_index) {
            size_t best = 0;
            for (size_t i = exclusive_local_ref_index; i > 0; i -= i & (~i + 1)) {
                if (fenwick[i].gen == current_gen) {
                    best = better(best, fenwick[i].state);
                }
            }
            return best;
        };
        const auto update_tree = [&fenwick, &better, &current_gen](
                                     size_t local_ref_index, size_t state_index, size_t limit) {
            for (size_t i = local_ref_index + 1; i <= limit; i += i & (~i + 1)) {
                const size_t cur = (fenwick[i].gen == current_gen) ? fenwick[i].state : 0;
                fenwick[i].state = better(cur, state_index);
                fenwick[i].gen = current_gen;
            }
        };

        size_t window_begin_index = 0;
        size_t window_end_index = 0;
        size_t comp_ref_begin = 0;
        size_t comp_ref_end = 0;

        const auto flush_component = [&]() {
            if (states.size() <= 1 || comp_ref_end <= comp_ref_begin) {
                return;
            }
            const size_t comp_len = comp_ref_end - comp_ref_begin;
            size_t best = query_tree(comp_len);
            while (best != 0) {
                const State& state = states[best];
                const int64_t query_ts = query_proj(*(queries.begin() + static_cast<std::ptrdiff_t>(state.query_index)));
                const int64_t ref_ts = ref_proj(*(refs.begin() + static_cast<std::ptrdiff_t>(state.ref_index)));
                results[state.query_index] = detail::make_match_result(
                    state.ref_index, query_ts, ref_ts, state.diff, tolerance_ns_);
                best = state.parent;
            }
            ++current_gen;
            states.resize(1);
        };

        const auto tol = tolerance_ns_;
        for (size_t q = 0; q < query_count; ++q) {
            const auto query_it = queries.begin() + static_cast<std::ptrdiff_t>(q);
            const int64_t query_ts = query_proj(*query_it);
            const int64_t min_ts = detail::saturating_sub_nonnegative(query_ts, tol);
            const int64_t max_ts = detail::saturating_add_nonnegative(query_ts, tol);
            while (window_begin_index < ref_count &&
                   ref_proj(*(refs.begin() + static_cast<std::ptrdiff_t>(window_begin_index))) < min_ts) {
                ++window_begin_index;
            }
            if (window_end_index < window_begin_index) window_end_index = window_begin_index;
            while (window_end_index < ref_count &&
                   ref_proj(*(refs.begin() + static_cast<std::ptrdiff_t>(window_end_index))) <= max_ts) {
                ++window_end_index;
            }

            if (window_begin_index >= window_end_index) {
                continue;
            }

            // Disjoint component: no earlier query could reach >= window_begin_index, and no future
            // query can reach < window_begin_index, so we can solve & flush the previous component.
            if (window_begin_index >= comp_ref_end) {
                flush_component();
                comp_ref_begin = window_begin_index;
            }
            if (window_end_index > comp_ref_end) {
                comp_ref_end = window_end_index;
            }
            const size_t fenwick_limit = ref_count - comp_ref_begin;

            // Defer this query's states until all its candidates are evaluated, preventing reuse of q.
            const size_t first_state_for_query = states.size();
            for (size_t r = window_begin_index; r < window_end_index; ++r) {
                const auto ref_it = refs.begin() + static_cast<std::ptrdiff_t>(r);
                const uint64_t diff = detail::safe_abs_diff(query_ts, ref_proj(*ref_it));
                const size_t local_r = r - comp_ref_begin;
                const size_t parent = query_tree(local_r); // only previous refs: strict one-to-one order
                State state;
                state.count = states[parent].count + 1;
                state.cost = add_cost(states[parent].cost, diff);
                state.parent = parent;
                state.query_index = q;
                state.ref_index = r;
                state.diff = diff;
                states.push_back(state);
            }
            for (size_t state_index = first_state_for_query; state_index < states.size(); ++state_index) {
                const size_t local_r = states[state_index].ref_index - comp_ref_begin;
                update_tree(local_r, state_index, fenwick_limit);
            }
        }

        flush_component();
        return results;
    }

private:
    int64_t tolerance_ns_;
};

} // namespace robo_sync
