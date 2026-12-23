#include "include/qa/sliding_window_stats.hpp"

#include <stdexcept>

namespace robo_sync {

SlidingWindowStats::SlidingWindowStats(size_t window_capacity)
    : ring_(window_capacity) {
    if (window_capacity == 0) {
        throw std::invalid_argument("window_capacity must be positive");
    }
}

void SlidingWindowStats::push_interval(uint64_t interval_ns, bool is_dropped) noexcept {
    if (count_ == ring_.size()) {
        const Entry& oldest = ring_[head_];
        interval_sum_ns_.sub(oldest.interval_ns);
        if (oldest.is_dropped) {
            --dropped_count_;
        }
    } else {
        ++count_;
    }

    ring_[head_] = Entry{interval_ns, is_dropped};
    interval_sum_ns_.add(interval_ns);
    if (is_dropped) {
        ++dropped_count_;
    }

    ++head_;
    if (head_ == ring_.size()) {
        head_ = 0;
    }
}

void SlidingWindowStats::reset() noexcept {
    head_ = 0;
    count_ = 0;
    dropped_count_ = 0;
    interval_sum_ns_ = Sum128{};
}

double SlidingWindowStats::local_mean_interval_ms() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    const long double mean_ns = interval_sum_ns_.to_long_double() / static_cast<long double>(count_);
    return static_cast<double>(mean_ns / 1'000'000.0L);
}

double SlidingWindowStats::local_freq_hz() const noexcept {
    if (count_ == 0 || interval_sum_ns_.is_zero()) {
        return 0.0;
    }
    const long double mean_ns = interval_sum_ns_.to_long_double() / static_cast<long double>(count_);
    return static_cast<double>(1'000'000'000.0L / mean_ns);
}

double SlidingWindowStats::local_drop_rate() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    return static_cast<double>(dropped_count_) / static_cast<double>(count_);
}

SlidingWindowSnapshot SlidingWindowStats::snapshot() const noexcept {
    SlidingWindowSnapshot snap;
    snap.sample_count = count_;
    snap.dropped_count = dropped_count_;
    if (count_ == 0) {
        return snap;
    }
    const long double mean_ns = interval_sum_ns_.to_long_double() / static_cast<long double>(count_);
    snap.local_mean_interval_ms = static_cast<double>(mean_ns / 1'000'000.0L);
    if (!interval_sum_ns_.is_zero()) {
        snap.local_freq_hz = static_cast<double>(1'000'000'000.0L / mean_ns);
    }
    snap.local_drop_rate = static_cast<double>(dropped_count_) / static_cast<double>(count_);
    return snap;
}

} // namespace robo_sync
