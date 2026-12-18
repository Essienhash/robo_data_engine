#include "include/qa/temporal_quality.hpp"

namespace robo_sync {

TemporalQualityAnalyzer::TemporalQualityAnalyzer(int64_t expected_period_ns,
                                                 int64_t drop_tolerance_ns)
    : expected_period_ns_(expected_period_ns), drop_tolerance_ns_(drop_tolerance_ns) {
    if (expected_period_ns <= 0) {
        throw std::invalid_argument("expected_period_ns must be positive");
    }
    if (drop_tolerance_ns < 0) {
        throw std::invalid_argument("drop_tolerance_ns must be non-negative");
    }
}

} // namespace robo_sync
