#pragma once

#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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

// A06 在线缓冲区满载策略（仅当 max_capacity > 0 时生效）：
// - ForceEmitOldest：满载时入堆并强制弹出堆顶最旧帧（严格保单调、不丢最新帧）。
// - DropNewest：满载时直接丢弃新到达帧并计入 dropped_overflow_frames()。
enum class ReorderOverflowPolicy {
    ForceEmitOldest,
    DropNewest
};

// A06 在线有界延迟重排缓冲区（vector 小顶堆 + 水位线 + 可选容量上限）：
// - 维护固定最大允许乱序延迟 max_delay_ns（>= 0）。
// - 每次 push 更新已见最大时间戳 max_seen_ts，并按水位线 watermark = max_seen_ts - max_delay_ns
//   （防 int64_t 下溢饱和）弹出所有 timestamp <= watermark 的就绪帧。
// - 若 max_capacity == 0，缓冲区容量无上限（在输入时间戳长期停滞时内存可能持续增长）；
//   若 max_capacity > 0，堆内元素数量严格受限于 max_capacity，满载时按 overflow_policy 处理。
// - 相同时间戳按入队序号升序弹出，保证在线重排同样稳定；堆清空时自动重置序号为 0，
//   并在极端情况下（next_seq_ 达 UINT64_MAX）对堆内节点原地压缩重编号以消除回绕风险。
// - 若新到达帧的 timestamp < last_emitted_ts（会破坏输出单调性），默认丢弃并计入
//   dropped_late_frames()，以严格保证输出流非降序。
template <typename T, typename Proj = detail::DefaultTimestampProj>
class BoundedReorderBuffer {
public:
    explicit BoundedReorderBuffer(
        int64_t max_delay_ns,
        Proj proj = {},
        size_t max_capacity = 0,
        ReorderOverflowPolicy overflow_policy = ReorderOverflowPolicy::ForceEmitOldest)
        : max_delay_ns_(max_delay_ns),
          proj_(std::move(proj)),
          max_capacity_(max_capacity),
          overflow_policy_(overflow_policy) {
        if (max_delay_ns < 0) {
            throw std::invalid_argument("max_delay_ns must be non-negative");
        }
        if (max_capacity_ > 0) {
            heap_.reserve(max_capacity_ + 1);
        }
    }

    int64_t max_delay_ns() const noexcept { return max_delay_ns_; }
    size_t max_capacity() const noexcept { return max_capacity_; }
    ReorderOverflowPolicy overflow_policy() const noexcept { return overflow_policy_; }
    size_t buffered_size() const noexcept { return heap_.size(); }
    bool empty() const noexcept { return heap_.empty(); }
    size_t dropped_late_frames() const noexcept { return dropped_late_frames_; }
    size_t dropped_overflow_frames() const noexcept { return dropped_overflow_frames_; }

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

        // 先按最新水位线排空已就绪旧帧，避免 DropNewest 满载时被滞留帧永久阻塞
        const int64_t watermark = detail::saturating_sub_nonnegative(max_seen_ts_, max_delay_ns_);
        while (!heap_.empty() && heap_.front().timestamp_ns <= watermark) {
            emit_top(out);
        }
        if (heap_.empty()) {
            next_seq_ = 0;
        }

        if (max_capacity_ > 0 && heap_.size() >= max_capacity_ &&
            overflow_policy_ == ReorderOverflowPolicy::DropNewest) {
            ++dropped_overflow_frames_;
            return;
        }

        if (next_seq_ == std::numeric_limits<uint64_t>::max()) {
            compact_sequences();
        }

        heap_.push_back(HeapNode{ts, next_seq_++, std::move(item)});
        std::push_heap(heap_.begin(), heap_.end(), GreaterNode{});

        if (max_capacity_ > 0 && heap_.size() > max_capacity_) {
            emit_top(out);
        }

        while (!heap_.empty() && heap_.front().timestamp_ns <= watermark) {
            emit_top(out);
        }

        if (heap_.empty()) {
            next_seq_ = 0;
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
        next_seq_ = 0;
    }

    std::vector<T> flush() {
        std::vector<T> remaining;
        flush(remaining);
        return remaining;
    }

    void reset() noexcept {
        heap_.clear();
        has_seen_ = false;
        max_seen_ts_ = 0;
        has_emitted_ = false;
        last_emitted_ts_ = 0;
        next_seq_ = 0;
        dropped_late_frames_ = 0;
        dropped_overflow_frames_ = 0;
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
        std::pop_heap(heap_.begin(), heap_.end(), GreaterNode{});
        HeapNode node = std::move(heap_.back());
        heap_.pop_back();
        last_emitted_ts_ = node.timestamp_ns;
        has_emitted_ = true;
        out.push_back(std::move(node.item));
    }

    void compact_sequences() {
        std::sort(heap_.begin(), heap_.end(), [](const HeapNode& lhs, const HeapNode& rhs) {
            if (lhs.timestamp_ns != rhs.timestamp_ns) {
                return lhs.timestamp_ns < rhs.timestamp_ns;
            }
            return lhs.seq < rhs.seq;
        });
        for (size_t i = 0; i < heap_.size(); ++i) {
            heap_[i].seq = static_cast<uint64_t>(i);
        }
        next_seq_ = static_cast<uint64_t>(heap_.size());
        std::make_heap(heap_.begin(), heap_.end(), GreaterNode{});
    }

    int64_t max_delay_ns_ = 0;
    Proj proj_{};
    size_t max_capacity_ = 0;
    ReorderOverflowPolicy overflow_policy_ = ReorderOverflowPolicy::ForceEmitOldest;
    std::vector<HeapNode> heap_;
    bool has_seen_ = false;
    int64_t max_seen_ts_ = 0;
    bool has_emitted_ = false;
    int64_t last_emitted_ts_ = 0;
    uint64_t next_seq_ = 0;
    size_t dropped_late_frames_ = 0;
    size_t dropped_overflow_frames_ = 0;
};

} // namespace robo_sync
