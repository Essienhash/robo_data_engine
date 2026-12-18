#include "include/sync/nearest_neighbor.hpp"

#include <algorithm>
#include <numeric>

namespace robo_sync {

// 容差合规性校验
LinearNearestNeighborMatcher::LinearNearestNeighborMatcher(int64_t tolerance_ns)
    : tolerance_ns_(detail::validate_tolerance(tolerance_ns)) {}

MatchResult LinearNearestNeighborMatcher::find_closest(
    const std::vector<int64_t>& ref_timestamps,
    int64_t target_ts) const
{
    return find_closest(ref_timestamps.begin(), ref_timestamps.end(), target_ts);
}

BinarySearchNearestNeighborMatcher::BinarySearchNearestNeighborMatcher(int64_t tolerance_ns)
    : tolerance_ns_(detail::validate_tolerance(tolerance_ns)) {}

MatchResult BinarySearchNearestNeighborMatcher::find_closest(
    const std::vector<int64_t>& sorted_ref_timestamps,
    int64_t target_ts) const
{
    return find_closest(sorted_ref_timestamps.begin(), sorted_ref_timestamps.end(), target_ts);
}

std::vector<MatchResult> BinarySearchNearestNeighborMatcher::match_sorted_batch(
    const std::vector<int64_t>& sorted_ref_timestamps,
    const std::vector<int64_t>& sorted_query_timestamps) const
{
    return match_sorted_batch(
        sorted_ref_timestamps.begin(), sorted_ref_timestamps.end(),
        sorted_query_timestamps.begin(), sorted_query_timestamps.end());
}

SyncStats compute_sync_stats(const std::vector<MatchResult>& results) {
    SyncStats stats;
    stats.total_queries = results.size();
    if (results.empty()) {
        return stats;
    }

    std::vector<uint64_t> valid_abs_errors;
    valid_abs_errors.reserve(results.size());
    double sum_ms = 0.0;

    for (const auto& res : results) {
        if (res.is_valid) {
            ++stats.valid_matches;
            // 保留对旧式聚合初始化 MatchResult 的兼容性。
            const uint64_t exact_error = (res.exact_abs_diff_ns == 0 && res.abs_diff_ns != 0)
                ? static_cast<uint64_t>(res.abs_diff_ns)
                : res.exact_abs_diff_ns;
            valid_abs_errors.push_back(exact_error);
            sum_ms += static_cast<double>(exact_error) / 1e6;
        }
    }

    stats.match_rate = static_cast<double>(stats.valid_matches) / static_cast<double>(stats.total_queries);
    if (!valid_abs_errors.empty()) {
        stats.mean_abs_error_ms = sum_ms / static_cast<double>(valid_abs_errors.size());
        const size_t p99_idx = static_cast<size_t>(0.99 * static_cast<double>(valid_abs_errors.size() - 1));
        std::nth_element(valid_abs_errors.begin(),
                         valid_abs_errors.begin() + static_cast<std::ptrdiff_t>(p99_idx),
                         valid_abs_errors.end());
        stats.p99_abs_error_ms = static_cast<double>(valid_abs_errors[p99_idx]) / 1e6;
    }

    return stats;
}

} // namespace robo_sync
