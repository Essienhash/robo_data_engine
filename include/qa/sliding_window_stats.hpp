#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace robo_sync {

struct SlidingWindowSnapshot {
    size_t sample_count = 0;
    size_t dropped_count = 0;
    double local_mean_interval_ms = 0.0;
    double local_freq_hz = 0.0;
    double local_drop_rate = 0.0;
};

// A05 在线滑动窗口统计器（定长环形缓冲区，O(1) 增量更新）：
// - 维护最近 W 个有效采样间隔及其丢帧标记，运行期零堆分配。
// - 内部采用 128 位无符号整数累加器，避免长期运行浮点漂移与 uint64_t 求和溢出。
class SlidingWindowStats {
public:
    explicit SlidingWindowStats(size_t window_capacity);

    void push_interval(uint64_t interval_ns, bool is_dropped = false) noexcept;
    void reset() noexcept;

    size_t capacity() const noexcept { return ring_.size(); }
    size_t size() const noexcept { return count_; }
    size_t dropped_count() const noexcept { return dropped_count_; }
    bool empty() const noexcept { return count_ == 0; }
    bool full() const noexcept { return count_ == ring_.size(); }

    double local_mean_interval_ms() const noexcept;
    double local_freq_hz() const noexcept;
    double local_drop_rate() const noexcept;
    SlidingWindowSnapshot snapshot() const noexcept;

private:
    struct Entry {
        uint64_t interval_ns = 0;
        bool is_dropped = false;
    };

    struct Sum128 {
        uint64_t high = 0;
        uint64_t low = 0;

        void add(uint64_t value) noexcept {
            const uint64_t prev = low;
            low += value;
            if (low < prev) {
                ++high;
            }
        }

        void sub(uint64_t value) noexcept {
            if (low < value) {
                --high;
            }
            low -= value;
        }

        bool is_zero() const noexcept { return high == 0 && low == 0; }

        long double to_long_double() const noexcept {
            // 2^64 = 18446744073709551616.0L
            constexpr long double kTwoPow64 = 18446744073709551616.0L;
            return static_cast<long double>(high) * kTwoPow64 + static_cast<long double>(low);
        }
    };

    std::vector<Entry> ring_;
    size_t head_ = 0;
    size_t count_ = 0;
    size_t dropped_count_ = 0;
    Sum128 interval_sum_ns_{};
};

} // namespace robo_sync
