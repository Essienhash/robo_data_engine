#pragma once

#include "include/sync/nearest_neighbor.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace robo_sync {

// B07 消费策略：
// - StrictAllAdvance：每组匹配完成后消费全部 M 路帧（严格不复用任何帧，下标严格递增）。
// - AdvanceMinOnly：每组匹配完成后仅推进该组中最早时间戳所在的流（非最早流可继续参与后续组）。
enum class ConsumePolicy {
    StrictAllAdvance,
    AdvanceMinOnly
};

// B07 分组优化目标：
// - GreedyMinSpan（默认）：命中容差窗口后在局部向前探测更小的 span，优先降低当前组跨度；
//   注意该贪心策略不保证全局最大组数（例如 A={0,5}, B={4,6}, tol=10 时会选跨度为 1 的 (A1,B0)
//   并消耗 A1，仅输出 1 组而非 (A0,B0),(A1,B1) 共 2 组）。
// - MaxCardinality：命中容差窗口后直接取最早满足容差的组合，不做局部跳过探测；
//   在 StrictAllAdvance 下可保证全局最大同步组数。
enum class MultiStreamObjective {
    GreedyMinSpan,
    MaxCardinality
};

// B07 多路最小时间跨度同步结果
struct MultiStreamMatch {
    std::vector<size_t> indices; // 各路传感器选中的样本下标，长度等于流数量 M
    uint64_t span_ns = 0;        // 该组帧的精确时间跨度: max_ts - min_ts
};

// B07 MultiStreamSpanMatcher：
// - 支持 M >= 2 路按时间戳非降序排列的传感器流。
// - 约束：每组匹配中每路各取 1 帧，满足 max_i(t_i) - min_i(t_i) <= tolerance_ns。
// - 策略：默认采用 GreedyMinSpan + StrictAllAdvance（局部最小跨度贪心，可能漏掉后续组）；
//   若业务要求不漏组（最大化同步组数），可传入 MultiStreamObjective::MaxCardinality。
// - 复杂度：O(N_total * M)，在 M = 3~6 的典型多传感器场景下无需额外堆分配。
class MultiStreamSpanMatcher {
public:
    explicit MultiStreamSpanMatcher(int64_t tolerance_ns);

    int64_t tolerance_ns() const noexcept { return tolerance_ns_; }

    std::vector<MultiStreamMatch> match(
        const std::vector<std::vector<int64_t>>& streams,
        ConsumePolicy policy = ConsumePolicy::StrictAllAdvance,
        MultiStreamObjective objective = MultiStreamObjective::GreedyMinSpan) const;

    template <typename StreamContainer, typename Proj = detail::DefaultTimestampProj,
              typename = std::enable_if_t<!std::is_same<std::decay_t<Proj>, ConsumePolicy>::value &&
                                          !std::is_same<std::decay_t<Proj>, MultiStreamObjective>::value>>
    std::vector<MultiStreamMatch> match(const StreamContainer& streams, Proj proj = {}) const {
        return match(streams, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::GreedyMinSpan, proj);
    }

    template <typename StreamContainer, typename Proj = detail::DefaultTimestampProj,
              typename = std::enable_if_t<!std::is_same<std::decay_t<Proj>, MultiStreamObjective>::value>>
    std::vector<MultiStreamMatch> match(const StreamContainer& streams,
                                        ConsumePolicy policy,
                                        Proj proj = {}) const {
        return match(streams, policy, MultiStreamObjective::GreedyMinSpan, proj);
    }

    template <typename StreamContainer, typename Proj = detail::DefaultTimestampProj>
    std::vector<MultiStreamMatch> match(const StreamContainer& streams,
                                        MultiStreamObjective objective,
                                        Proj proj = {}) const {
        return match(streams, ConsumePolicy::StrictAllAdvance, objective, proj);
    }

    template <typename StreamContainer, typename Proj = detail::DefaultTimestampProj>
    std::vector<MultiStreamMatch> match(const StreamContainer& streams,
                                        ConsumePolicy policy,
                                        MultiStreamObjective objective,
                                        Proj proj = {}) const {
        const size_t stream_count = streams.size();
        if (stream_count < 2) {
            throw std::invalid_argument("MultiStreamSpanMatcher requires at least 2 streams");
        }

        std::vector<size_t> sizes(stream_count, 0);
        for (size_t s = 0; s < stream_count; ++s) {
            using StreamIt = decltype(streams[s].begin());
            detail::require_random_access_iterator<StreamIt>();

            if (!detail::is_sorted_by_timestamp(streams[s].begin(), streams[s].end(), proj)) {
                throw std::invalid_argument("all streams must be sorted in nondecreasing order");
            }
            sizes[s] = static_cast<size_t>(std::distance(streams[s].begin(), streams[s].end()));
            if (sizes[s] == 0) {
                return {};
            }
        }

        const auto eval_window = [&](const std::vector<size_t>& cursors,
                                     size_t& out_min_stream,
                                     int64_t& out_min_ts,
                                     int64_t& out_max_ts,
                                     uint64_t& out_span) {
            int64_t min_ts = proj(streams[0][cursors[0]]);
            int64_t max_ts = min_ts;
            out_min_stream = 0;

            for (size_t s = 1; s < stream_count; ++s) {
                const int64_t ts = proj(streams[s][cursors[s]]);
                if (ts < min_ts) {
                    min_ts = ts;
                    out_min_stream = s;
                }
                if (ts > max_ts) {
                    max_ts = ts;
                }
            }
            out_min_ts = min_ts;
            out_max_ts = max_ts;
            out_span = detail::safe_abs_diff(max_ts, min_ts);
        };

        std::vector<MultiStreamMatch> results;
        std::vector<size_t> idx(stream_count, 0);
        const uint64_t tol = static_cast<uint64_t>(tolerance_ns_);

        while (true) {
            bool any_exhausted = false;
            for (size_t s = 0; s < stream_count; ++s) {
                if (idx[s] >= sizes[s]) {
                    any_exhausted = true;
                    break;
                }
            }
            if (any_exhausted) {
                break;
            }

            size_t min_stream = 0;
            int64_t win_min_ts = 0;
            int64_t win_max_ts = 0;
            uint64_t span = 0;
            eval_window(idx, min_stream, win_min_ts, win_max_ts, span);

            if (span > tol) {
                ++idx[min_stream];
                continue;
            }

            // 命中容差窗口：GreedyMinSpan 在局部向前探测更小跨度；MaxCardinality 直接取最早有效组
            std::vector<size_t> best_idx = idx;
            uint64_t best_span = span;
            size_t best_min_stream = min_stream;
            if (objective == MultiStreamObjective::GreedyMinSpan) {
                std::vector<size_t> probe = idx;
                int64_t probe_min_ts = win_min_ts;
                int64_t probe_max_ts = win_max_ts;

                while (best_span > 0) {
                    // 任何能严格缩小 span 的组合都必须推进当前全部并列最早的流
                    bool can_advance_all_min = true;
                    for (size_t s = 0; s < stream_count; ++s) {
                        if (proj(streams[s][probe[s]]) == probe_min_ts) {
                            if (probe[s] + 1 >= sizes[s]) {
                                can_advance_all_min = false;
                                break;
                            }
                            ++probe[s];
                        }
                    }
                    if (!can_advance_all_min) {
                        break;
                    }

                    size_t next_min_stream = 0;
                    int64_t next_min_ts = 0;
                    int64_t next_max_ts = 0;
                    uint64_t next_span = 0;
                    eval_window(probe, next_min_stream, next_min_ts, next_max_ts, next_span);

                    if (next_span < best_span) {
                        best_span = next_span;
                        best_idx = probe;
                        best_min_stream = next_min_stream;
                        probe_min_ts = next_min_ts;
                        probe_max_ts = next_max_ts;
                    } else if (next_span == best_span && next_max_ts == probe_max_ts) {
                        // 右端点未移动（例如单流存在重复时间戳），继续向内收缩左端点
                        probe_min_ts = next_min_ts;
                    } else {
                        break;
                    }
                }
            }

            results.push_back(MultiStreamMatch{best_idx, best_span});

            if (policy == ConsumePolicy::StrictAllAdvance) {
                // 严格不复用：消费本组选中的所有帧
                for (size_t s = 0; s < stream_count; ++s) {
                    idx[s] = best_idx[s] + 1;
                }
            } else {
                // 仅推进最早时间戳所在的流（至少推进 best_min_stream 保证前向终止性）
                const int64_t best_min_ts = proj(streams[best_min_stream][best_idx[best_min_stream]]);
                for (size_t s = 0; s < stream_count; ++s) {
                    if (proj(streams[s][best_idx[s]]) == best_min_ts) {
                        idx[s] = best_idx[s] + 1;
                    } else {
                        idx[s] = best_idx[s];
                    }
                }
            }
        }

        return results;
    }

private:
    int64_t tolerance_ns_;
};

} // namespace robo_sync
