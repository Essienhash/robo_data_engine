#pragma once

#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace robo_sync {

// A06 离线稳定重排：按时间戳非降序排列，同时严格保持相同时间戳元素的原始到达顺序。
template <typename RandomIt, typename Proj = detail::DefaultTimestampProj>
void sort_by_timestamp_stable(RandomIt first, RandomIt last, Proj proj = {}) {
    detail::require_random_access_iterator<RandomIt>();
    std::stable_sort(first, last, [&proj](const auto& lhs, const auto& rhs) {
        return proj(lhs) < proj(rhs);
    });
}

template <typename Container, typename Proj = detail::DefaultTimestampProj>
void sort_by_timestamp_stable(Container& seq, Proj proj = {}) {
    sort_by_timestamp_stable(seq.begin(), seq.end(), proj);
}

// A06 在线有界延迟重排缓冲区（小顶堆 + 水位线）：
// - 维护固定最大允许乱序延迟 max_delay_ns（>= 0）。
// - 每次 push 更新已见最大时间戳 max_seen_ts，并按水位线 watermark = max_seen_ts - max_delay_ns
//   （防 int64_t 下溢饱和）弹出所有 timestamp <= watermark 的就绪帧。
// - 相同时间戳按入队序号升序弹出，保证在线重排同样稳定。
// - 若新到达帧的 timestamp < last_emitted_ts（超过最大延迟窗口才到达），默认丢弃并计入
//   dropped_late_frames()，以严格保证输出流非降序（不破坏下游同步器的有序前提）。
template <typename T, typename Proj = detail::DefaultTimestampProj>
class BoundedReorderBuffer {
public:
    explicit BoundedReorderBuffer(int64_t max_delay_ns, Proj proj = {})
        : max_delay_ns_(max_delay_ns), proj_(std::move(proj)) {
        if (max_delay_ns < 0) {
            throw std::invalid_argument("max_delay_ns must be non-negative");
        }
    }

    int64_t max_delay_ns() const noexcept { return max_delay_ns_; }
    size_t buffered_size() const noexcept { return heap_.size(); }
    bool empty() const noexcept { return heap_.empty(); }
    size_t dropped_late_frames() const noexcept { return dropped_late_frames_; }

    void push_and_pop(T item, std::vector<T>& out) {
        const int64_t ts = proj_(item);
        if (has_emitted_ && ts < last_emitted_ts_) {
            ++dropped_late_frames_;
            return;
        }

        if (!has_seen_ || ts > max_seen_ts_) {
            max_seen_ts_ = ts;
            has_seen_ = true;
        }

        heap_.push(HeapNode{ts, next_seq_++, std::move(item)});

        const int64_t watermark = detail::saturating_sub_nonnegative(max_seen_ts_, max_delay_ns_);
        while (!heap_.empty() && heap_.top().timestamp_ns <= watermark) {
            emit_top(out);
        }
    }

    std::vector<T> push(T item) {
        std::vector<T> ready;
        push_and_pop(std::move(item), ready);
        return ready;
    }

    void flush(std::vector<T>& out) {
        out.reserve(out.size() + heap_.size());
        while (!heap_.empty()) {
            emit_top(out);
        }
    }

    std::vector<T> flush() {
        std::vector<T> remaining;
        flush(remaining);
        return remaining;
    }

    void reset() noexcept {
        heap_ = std::priority_queue<HeapNode, std::vector<HeapNode>, GreaterNode>{};
        has_seen_ = false;
        max_seen_ts_ = 0;
        has_emitted_ = false;
        last_emitted_ts_ = 0;
        next_seq_ = 0;
        dropped_late_frames_ = 0;
    }

private:
    struct HeapNode {
        int64_t timestamp_ns = 0;
        uint64_t seq = 0;
        T item;
    };

    struct GreaterNode {
        bool operator()(const HeapNode& lhs, const HeapNode& rhs) const noexcept {
            if (lhs.timestamp_ns != rhs.timestamp_ns) {
                return lhs.timestamp_ns > rhs.timestamp_ns;
            }
            return lhs.seq > rhs.seq;
        }
    };

    void emit_top(std::vector<T>& out) {
        // std::priority_queue::top() returns const reference; move via const_cast is safe since we pop immediately.
        HeapNode node = std::move(const_cast<HeapNode&>(heap_.top()));
        heap_.pop();
        last_emitted_ts_ = node.timestamp_ns;
        has_emitted_ = true;
        out.push_back(std::move(node.item));
    }

    int64_t max_delay_ns_ = 0;
    Proj proj_{};
    std::priority_queue<HeapNode, std::vector<HeapNode>, GreaterNode> heap_;
    bool has_seen_ = false;
    int64_t max_seen_ts_ = 0;
    bool has_emitted_ = false;
    int64_t last_emitted_ts_ = 0;
    uint64_t next_seq_ = 0;
    size_t dropped_late_frames_ = 0;
};

} // namespace robo_sync
