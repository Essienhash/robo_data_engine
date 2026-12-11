#include "include/sync/multi_stream_matcher.hpp"

namespace robo_sync {

MultiStreamSpanMatcher::MultiStreamSpanMatcher(int64_t tolerance_ns)
    : tolerance_ns_(detail::validate_tolerance(tolerance_ns)) {}

std::vector<MultiStreamMatch> MultiStreamSpanMatcher::match(
    const std::vector<std::vector<int64_t>>& streams,
    ConsumePolicy policy,
    MultiStreamObjective objective) const
{
    return match<std::vector<std::vector<int64_t>>>(streams, policy, objective);
}

} // namespace robo_sync
