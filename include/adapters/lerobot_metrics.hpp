#pragma once

#include "include/calib/resampler.hpp"
#include "include/qa/sliding_window_stats.hpp"
#include "include/qa/temporal_quality.hpp"
#include "include/sync/nearest_neighbor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace robo_sync::adapters {

struct LeRobotEpisodeInput {
    int64_t episode_index = 0;
    double fps = 30.0;
    int64_t max_gap_ns = 0; // <= 0 时自动取 round(1.5 * nominal_period_ns)
    std::vector<int64_t> timestamps_ns;
    std::vector<std::vector<double>> states;  // 可选；非空时与 timestamps_ns 等长
    std::vector<std::vector<double>> actions; // 可选；非空时与 timestamps_ns 等长
};

struct LeRobotEpisodeMetrics {
    int64_t episode_index = 0;
    int64_t nominal_period_ns = 0;
    int64_t max_gap_ns = 0;
    size_t total_frames = 0;
    size_t valid_intervals = 0;
    bool is_monotonic = true;
    size_t backward_jumps = 0;
    size_t duplicates = 0;
    double actual_freq_hz = 0.0;
    double mean_interval_ms = 0.0;
    double rms_deviation_ms = 0.0;
    double max_deviation_ms = 0.0;
    size_t estimated_dropped_frames = 0;
    size_t drop_gap_count = 0;
    double peak_sliding_drop_rate = 0.0;

    // 均匀 fps 网格重采样指标（严格单 Episode 隔离，禁止跨 Episode 保持动作）
    bool resample_skipped_non_monotonic = false;
    size_t target_grid_frames = 0;
    bool has_state = false;
    bool has_action = false;
    size_t state_raw_count = 0;
    size_t state_interp_count = 0;
    size_t state_invalid_gap_count = 0;
    size_t action_raw_count = 0;
    size_t action_zoh_count = 0;
    size_t action_invalid_gap_count = 0;
    double state_valid_ratio = 0.0;
    double action_valid_ratio = 0.0;
    double joint_resample_valid_ratio = 0.0;
    bool zoh_causality_verified = true;
};

// 严格因果校验：对任意目标时刻 target_ts，ZOH 输出必须满足
// j = max{i : t_i <= target_ts} 且 target_ts - t_j <= max_gap_ns，绝不泄漏未来动作。
inline bool verify_zoh_causality(const std::vector<StampedSample<std::vector<double>>>& src,
                                 const std::vector<int64_t>& targets,
                                 const std::vector<ResampledSample<std::vector<double>>>& out,
                                 int64_t max_gap_ns) {
    if (targets.size() != out.size()) return false;
    for (size_t k = 0; k < targets.size(); ++k) {
        const int64_t t = targets[k];
        const auto& r = out[k];
        if (r.timestamp_ns != t) return false;

        auto it = std::upper_bound(
            src.begin(), src.end(), t,
            [](int64_t val, const StampedSample<std::vector<double>>& s) {
                return val < s.timestamp_ns;
            });
        if (it == src.begin()) {
            // 首帧之前必须为 INVALID_GAP，绝不能取未来动作
            if (r.is_valid || r.quality != ResampleQuality::INVALID_GAP) return false;
            continue;
        }
        const auto& expected_src = *std::prev(it);
        const uint64_t gap = robo_sync::detail::safe_abs_diff(t, expected_src.timestamp_ns);
        const bool expected_finite = robo_sync::detail::is_finite_value(expected_src.data);
        const bool should_be_valid =
            expected_finite && (gap <= static_cast<uint64_t>(max_gap_ns));
        if (r.is_valid != should_be_valid) return false;
        if (should_be_valid) {
            if (r.gap_ns != gap) return false;
            if (r.value != expected_src.data) return false;
            const auto expected_q = (gap == 0) ? ResampleQuality::RAW : ResampleQuality::ZOH;
            if (r.quality != expected_q) return false;
        } else if (r.quality != ResampleQuality::INVALID_GAP) {
            return false;
        }
    }
    return true;
}

inline LeRobotEpisodeMetrics evaluate_lerobot_episode(const LeRobotEpisodeInput& ep,
                                                      size_t sliding_window_size = 50) {
    if (!std::isfinite(ep.fps) || !(ep.fps > 0.0)) {
        throw std::invalid_argument("LeRobot episode fps must be finite and > 0");
    }
    if (!ep.states.empty() && ep.states.size() != ep.timestamps_ns.size()) {
        throw std::invalid_argument("states length must match timestamps_ns length");
    }
    if (!ep.actions.empty() && ep.actions.size() != ep.timestamps_ns.size()) {
        throw std::invalid_argument("actions length must match timestamps_ns length");
    }
    if (!ep.states.empty()) {
        const size_t dim = ep.states.front().size();
        for (size_t i = 1; i < ep.states.size(); ++i) {
            if (ep.states[i].size() != dim) {
                throw std::invalid_argument("inconsistent observation.state dimension within episode");
            }
        }
    }
    if (!ep.actions.empty()) {
        const size_t dim = ep.actions.front().size();
        for (size_t i = 1; i < ep.actions.size(); ++i) {
            if (ep.actions[i].size() != dim) {
                throw std::invalid_argument("inconsistent action dimension within episode");
            }
        }
    }

    const int64_t nominal_period_ns = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(1'000'000'000.0 / ep.fps)));
    const int64_t drop_tol_ns = std::max<int64_t>(1, nominal_period_ns / 2);
    const int64_t effective_max_gap_ns =
        (ep.max_gap_ns > 0) ? ep.max_gap_ns : (nominal_period_ns + drop_tol_ns);

    LeRobotEpisodeMetrics m;
    m.episode_index = ep.episode_index;
    m.nominal_period_ns = nominal_period_ns;
    m.max_gap_ns = effective_max_gap_ns;
    m.has_state = !ep.states.empty();
    m.has_action = !ep.actions.empty();

    // 1. A01-A04 TemporalQualityAnalyzer
    const TemporalQualityAnalyzer qa(nominal_period_ns, drop_tol_ns);
    const auto rep = qa.analyze(ep.timestamps_ns);
    m.total_frames = rep.total_samples;
    m.valid_intervals = rep.valid_intervals;
    m.is_monotonic = rep.is_monotonic;
    m.backward_jumps = rep.backward_jump_indices.size();
    m.duplicates = rep.duplicate_indices.size();
    m.actual_freq_hz = rep.actual_freq_hz;
    m.mean_interval_ms = rep.mean_interval_ms;
    m.rms_deviation_ms = rep.jitter_std_ms;
    m.max_deviation_ms = rep.max_jitter_ms;
    m.estimated_dropped_frames = rep.estimated_dropped_frames;
    m.drop_gap_count = rep.drop_gaps.size();

    // 2. A05 SlidingWindowStats
    if (ep.timestamps_ns.size() >= 2) {
        const size_t win_sz = std::max<size_t>(1, std::min(sliding_window_size, ep.timestamps_ns.size() - 1));
        SlidingWindowStats sw(win_sz);
        const uint64_t drop_threshold =
            static_cast<uint64_t>(nominal_period_ns) + static_cast<uint64_t>(drop_tol_ns);
        for (size_t i = 1; i < ep.timestamps_ns.size(); ++i) {
            if (ep.timestamps_ns[i] <= ep.timestamps_ns[i - 1]) continue;
            const uint64_t dt = robo_sync::detail::safe_abs_diff(ep.timestamps_ns[i], ep.timestamps_ns[i - 1]);
            sw.push_interval(dt, dt > drop_threshold);
            if (sw.local_drop_rate() > m.peak_sliding_drop_rate) {
                m.peak_sliding_drop_rate = sw.local_drop_rate();
            }
        }
    }

    if (ep.timestamps_ns.empty()) {
        return m;
    }

    if (!m.is_monotonic) {
        m.resample_skipped_non_monotonic = true;
        return m;
    }

    // 3. 构造单 Episode 内部均匀 fps 目标时间轴 [t_start, t_end]
    const int64_t t_start = ep.timestamps_ns.front();
    const int64_t t_end = ep.timestamps_ns.back();
    const uint64_t span_ns = robo_sync::detail::safe_abs_diff(t_end, t_start);
    const double step_ns = 1'000'000'000.0 / ep.fps;
    const size_t grid_count =
        (span_ns == 0) ? 1 : static_cast<size_t>(std::floor(static_cast<double>(span_ns) / step_ns)) + 1;

    std::vector<int64_t> target_grid;
    target_grid.reserve(grid_count);
    for (size_t k = 0; k < grid_count; ++k) {
        const int64_t offset = static_cast<int64_t>(std::llround(static_cast<double>(k) * step_ns));
        const int64_t t = t_start + offset;
        if (t > t_end) break;
        target_grid.push_back(t);
    }
    if (target_grid.empty()) {
        target_grid.push_back(t_start);
    }
    m.target_grid_frames = target_grid.size();

    const TimeSeriesResampler resampler(effective_max_gap_ns);
    std::vector<ResampledSample<std::vector<double>>> r_state;
    std::vector<ResampledSample<std::vector<double>>> r_action;

    if (m.has_state) {
        std::vector<StampedSample<std::vector<double>>> src_state;
        src_state.reserve(ep.timestamps_ns.size());
        for (size_t i = 0; i < ep.timestamps_ns.size(); ++i) {
            src_state.push_back({ep.timestamps_ns[i], ep.states[i]});
        }
        r_state = resampler.resample(src_state, target_grid, ResampleMode::Linear);
        for (const auto& r : r_state) {
            if (!r.is_valid) ++m.state_invalid_gap_count;
            else if (r.quality == ResampleQuality::RAW) ++m.state_raw_count;
            else ++m.state_interp_count;
        }
        m.state_valid_ratio =
            static_cast<double>(m.state_raw_count + m.state_interp_count) /
            static_cast<double>(m.target_grid_frames);
    }

    if (m.has_action) {
        std::vector<StampedSample<std::vector<double>>> src_action;
        src_action.reserve(ep.timestamps_ns.size());
        for (size_t i = 0; i < ep.timestamps_ns.size(); ++i) {
            src_action.push_back({ep.timestamps_ns[i], ep.actions[i]});
        }
        r_action = resampler.resample(src_action, target_grid, ResampleMode::ZeroOrderHold);
        m.zoh_causality_verified = verify_zoh_causality(src_action, target_grid, r_action, effective_max_gap_ns);
        for (const auto& r : r_action) {
            if (!r.is_valid) ++m.action_invalid_gap_count;
            else if (r.quality == ResampleQuality::RAW) ++m.action_raw_count;
            else ++m.action_zoh_count;
        }
        m.action_valid_ratio =
            static_cast<double>(m.action_raw_count + m.action_zoh_count) /
            static_cast<double>(m.target_grid_frames);
    }

    size_t joint_valid = 0;
    for (size_t k = 0; k < m.target_grid_frames; ++k) {
        const bool s_ok = !m.has_state || r_state[k].is_valid;
        const bool a_ok = !m.has_action || r_action[k].is_valid;
        if (s_ok && a_ok) ++joint_valid;
    }
    m.joint_resample_valid_ratio =
        static_cast<double>(joint_valid) / static_cast<double>(m.target_grid_frames);
    return m;
}

} // namespace robo_sync::adapters
