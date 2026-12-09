#include "include/sync/window_and_unique_matcher.hpp"

#include <limits>

namespace robo_sync {
namespace detail {

int64_t saturating_sub_nonnegative(int64_t value, int64_t offset) noexcept {
    const int64_t min_value = std::numeric_limits<int64_t>::min();
    return value < min_value + offset ? min_value : value - offset;
}

int64_t saturating_add_nonnegative(int64_t value, int64_t offset) noexcept {
    const int64_t max_value = std::numeric_limits<int64_t>::max();
    return value > max_value - offset ? max_value : value + offset;
}

} // namespace detail

OneToOneBatchMatcher::OneToOneBatchMatcher(int64_t tolerance_ns)
    : tolerance_ns_(detail::validate_tolerance(tolerance_ns)) {}

} // namespace robo_sync
