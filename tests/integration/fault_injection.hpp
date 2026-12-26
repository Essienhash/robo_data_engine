#pragma once

#include "include/calib/clock_calibration.hpp"
#include "include/calib/resampler.hpp"
#include "include/sync/nearest_neighbor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace robo_sync::integration {

constexpr double kPi = 3.14159265358979323846;
constexpr int64_t kMs = 1'000'000LL;
constexpr int64_t kSec = 1'000'000'000LL;
constexpr int64_t kBaseTs = 1'700'000'000'000'000'000LL;

// Cross-platform deterministic PRNG (SplitMix64): identical streams on libstdc++ and libc++.
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) noexcept : state_(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double normal01() noexcept {
        const double u1 = std::max(uniform01(), 1e-15);
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }

    double truncated_normal(double sigma, double limit) noexcept {
        for (int attempt = 0; attempt < 32; ++attempt) {
            const double val = normal01() * sigma;
            if (std::abs(val) <= limit) {
                return val;
            }
        }
        const double val = normal01() * sigma;
        return std::max(-limit, std::min(limit, val));
    }

private:
    uint64_t state_;
};

// Analytic ground-truth sensor signals
inline double ground_truth_joint(int64_t ts_ns) noexcept {
    const double t_s = static_cast<double>(ts_ns - kBaseTs) / static_cast<double>(kSec);
    return 0.5 * std::sin(2.0 * kPi * 0.25 * t_s);
}

inline Quaternion ground_truth_imu(int64_t ts_ns) noexcept {
    const double t_s = static_cast<double>(ts_ns - kBaseTs) / static_cast<double>(kSec);
    const double half_angle = 0.2 * t_s; // 0.4 rad/s constant Z rotation
    return Quaternion{std::cos(half_angle), 0.0, 0.0, std::sin(half_angle)};
}

inline double quaternion_angular_error_rad(const Quaternion& a, const Quaternion& b) {
    const double dot = std::abs(Quaternion::dot(a.normalized(), b.normalized()));
    return 2.0 * std::acos(std::min(1.0, dot));
}

inline std::vector<int64_t> make_target_30hz_timeline(size_t frame_count = 300) {
    std::vector<int64_t> ts;
    ts.reserve(frame_count);
    for (size_t k = 0; k < frame_count; ++k) {
        ts.push_back(kBaseTs + (static_cast<int64_t>(k) * kSec) / 30);
    }
    return ts;
}

inline std::vector<StampedSample<double>> make_joint_100hz(size_t frame_count = 1001) {
    std::vector<StampedSample<double>> samples;
    samples.reserve(frame_count);
    for (size_t k = 0; k < frame_count; ++k) {
        const int64_t ts = kBaseTs + static_cast<int64_t>(k) * 10 * kMs;
        samples.push_back(StampedSample<double>{ts, ground_truth_joint(ts)});
    }
    return samples;
}

inline std::vector<StampedSample<Quaternion>> make_imu_200hz(size_t frame_count = 2001) {
    std::vector<StampedSample<Quaternion>> samples;
    samples.reserve(frame_count);
    for (size_t k = 0; k < frame_count; ++k) {
        const int64_t ts = kBaseTs + static_cast<int64_t>(k) * 5 * kMs;
        samples.push_back(StampedSample<Quaternion>{ts, ground_truth_imu(ts)});
    }
    return samples;
}

inline std::vector<StampedSample<double>> make_action_10hz(size_t frame_count = 101) {
    std::vector<StampedSample<double>> samples;
    samples.reserve(frame_count);
    for (size_t k = 0; k < frame_count; ++k) {
        const int64_t ts = kBaseTs + static_cast<int64_t>(k) * 100 * kMs;
        samples.push_back(StampedSample<double>{ts, static_cast<double>(k % 5)});
    }
    return samples;
}

// ==========================================
// Composable Fault Injectors (T02 - T09)
// ==========================================

// T02: Inject truncated Gaussian jitter onto timestamps (preserving endpoint coverage if needed).
template <typename T>
void inject_timestamp_jitter(std::vector<StampedSample<T>>& samples,
                             double sigma_ns,
                             double max_abs_ns,
                             SplitMix64& rng,
                             bool keep_endpoints = true) {
    if (samples.empty()) return;
    const size_t begin = keep_endpoints ? 1 : 0;
    const size_t end = keep_endpoints ? samples.size() - 1 : samples.size();
    for (size_t i = begin; i < end; ++i) {
        const int64_t jitter = static_cast<int64_t>(std::llround(rng.truncated_normal(sigma_ns, max_abs_ns)));
        samples[i].timestamp_ns += jitter;
    }
}

// T03: Swap non-overlapping adjacent pairs (10ms <= 15ms window) and return exact backward jump indices.
template <typename T>
std::vector<size_t> inject_bounded_reorder(std::vector<StampedSample<T>>& samples,
                                           double swap_prob,
                                           SplitMix64& rng) {
    std::vector<size_t> backward_indices;
    size_t i = 1;
    while (i + 1 < samples.size()) {
        if (rng.uniform01() < swap_prob) {
            std::swap(samples[i], samples[i + 1]);
            backward_indices.push_back(i + 1);
            i += 3; // guarantee non-overlapping swaps so max delay == 1 period (10ms <= 15ms)
        } else {
            ++i;
        }
    }
    return backward_indices;
}

// T04: Drop isolated single interior frames (never adjacent, never endpoints, never in protected indices).
template <typename T>
size_t inject_isolated_drops(std::vector<StampedSample<T>>& samples,
                             size_t target_drop_count,
                             SplitMix64& rng,
                             const std::vector<size_t>& protected_indices = {}) {
    std::vector<bool> is_protected(samples.size(), false);
    if (!samples.empty()) {
        is_protected.front() = true;
        is_protected.back() = true;
    }
    for (size_t idx : protected_indices) {
        if (idx < samples.size()) {
            is_protected[idx] = true;
        }
    }

    std::vector<bool> dropped(samples.size(), false);
    size_t dropped_count = 0;
    for (size_t attempt = 0; attempt < samples.size() * 20 && dropped_count < target_drop_count; ++attempt) {
        if (samples.size() < 3) break;
        const size_t idx = 1 + static_cast<size_t>(rng.next_u64() % (samples.size() - 2));
        if (is_protected[idx] || dropped[idx] || dropped[idx - 1] || dropped[idx + 1]) {
            continue;
        }
        dropped[idx] = true;
        ++dropped_count;
    }

    std::vector<StampedSample<T>> filtered;
    filtered.reserve(samples.size() - dropped_count);
    for (size_t i = 0; i < samples.size(); ++i) {
        if (!dropped[i]) {
            filtered.push_back(samples[i]);
        }
    }
    samples = std::move(filtered);
    return dropped_count;
}

// T05: Remove contiguous outage [start_idx, end_idx).
template <typename T>
size_t inject_contiguous_outage(std::vector<StampedSample<T>>& samples,
                                size_t start_idx,
                                size_t end_idx) {
    if (start_idx >= end_idx || end_idx > samples.size()) {
        return 0;
    }
    const size_t count = end_idx - start_idx;
    samples.erase(samples.begin() + static_cast<std::ptrdiff_t>(start_idx),
                  samples.begin() + static_cast<std::ptrdiff_t>(end_idx));
    return count;
}

// T06: Insert duplicate frames at distinct interior indices; returns exact duplicate indices in mutated vector.
template <typename T>
std::vector<size_t> inject_duplicates(std::vector<StampedSample<T>>& samples,
                                      size_t dup_count,
                                      SplitMix64& rng) {
    std::vector<size_t> chosen;
    std::vector<bool> used(samples.size(), false);
    for (size_t attempt = 0; attempt < samples.size() * 20 && chosen.size() < dup_count; ++attempt) {
        if (samples.size() < 3) break;
        const size_t idx = 1 + static_cast<size_t>(rng.next_u64() % (samples.size() - 2));
        if (used[idx]) continue;
        used[idx] = true;
        chosen.push_back(idx);
    }
    std::sort(chosen.begin(), chosen.end());

    std::vector<StampedSample<T>> out;
    out.reserve(samples.size() + chosen.size());
    std::vector<size_t> dup_indices;
    dup_indices.reserve(chosen.size());
    size_t c = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        out.push_back(samples[i]);
        if (c < chosen.size() && chosen[c] == i) {
            dup_indices.push_back(out.size());
            out.push_back(samples[i]);
            ++c;
        }
    }
    samples = std::move(out);
    return dup_indices;
}

// T07: Deduplicate consecutive identical timestamps (keeping first arrival).
template <typename T>
std::vector<StampedSample<T>> deduplicate_by_timestamp(const std::vector<StampedSample<T>>& samples) {
    std::vector<StampedSample<T>> out;
    out.reserve(samples.size());
    for (const auto& s : samples) {
        if (out.empty() || out.back().timestamp_ns != s.timestamp_ns) {
            out.push_back(s);
        }
    }
    return out;
}

// T08: Generate drifted slave timestamps satisfying master ≈ slope * slave + offset + noise.
// Specifically: slave_i = round((master_i - offset_ns) / slope) + noise_i (relative to kBaseTs anchor).
inline std::vector<int64_t> make_drifted_slave_timestamps(const std::vector<int64_t>& master_ts,
                                                          double slope,
                                                          int64_t offset_ns,
                                                          double noise_sigma_ns,
                                                          SplitMix64& rng) {
    std::vector<int64_t> slave;
    slave.reserve(master_ts.size());
    for (int64_t m : master_ts) {
        const long double rel_master = static_cast<long double>(m - kBaseTs) - static_cast<long double>(offset_ns);
        const long double rel_slave = rel_master / static_cast<long double>(slope);
        const double noise = noise_sigma_ns > 0.0
            ? rng.truncated_normal(noise_sigma_ns, 3.0 * noise_sigma_ns)
            : 0.0;
        const int64_t ts = kBaseTs + static_cast<int64_t>(std::llround(rel_slave + static_cast<long double>(noise)));
        slave.push_back(ts);
    }
    return slave;
}

// T09: Inject persistent step (for ts >= step_start_ts) and isolated single-point spikes at exact timestamps.
inline void inject_step_and_spikes(std::vector<StampedSample<double>>& samples,
                                   int64_t step_start_ts,
                                   double step_amp,
                                   const std::vector<int64_t>& spike_timestamps,
                                   double spike_amp) {
    for (auto& s : samples) {
        if (s.timestamp_ns >= step_start_ts) {
            s.data += step_amp;
        }
        for (int64_t spike_ts : spike_timestamps) {
            if (s.timestamp_ns == spike_ts) {
                s.data += spike_amp;
                break;
            }
        }
    }
}

} // namespace robo_sync::integration
