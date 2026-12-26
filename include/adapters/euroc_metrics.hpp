#pragma once

#include "include/adapters/euroc_loader.hpp"
#include "include/calib/clock_calibration.hpp"
#include "include/calib/resampler.hpp"
#include "include/qa/reorder_buffer.hpp"
#include "include/qa/sliding_window_stats.hpp"
#include "include/qa/temporal_quality.hpp"
#include "include/sync/multi_stream_matcher.hpp"
#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace robo_sync::adapters {

constexpr int64_t kNsPerMs = 1'000'000LL;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

struct DistributionStats {
    size_t count = 0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max_val = 0.0;
    double rmse = 0.0;
};

inline DistributionStats compute_distribution_stats(std::vector<double> values) {
    DistributionStats s;
    if (values.empty()) return s;
    s.count = values.size();
    std::sort(values.begin(), values.end());

    long double sum = 0.0L;
    long double sq_sum = 0.0L;
    for (double v : values) {
        sum += static_cast<long double>(v);
        sq_sum += static_cast<long double>(v) * static_cast<long double>(v);
    }
    s.mean = static_cast<double>(sum / static_cast<long double>(s.count));
    s.rmse = static_cast<double>(std::sqrt(sq_sum / static_cast<long double>(s.count)));
    s.max_val = values.back();

    auto pct = [&](double p) -> double {
        if (s.count == 1) return values[0];
        const double pos = p * static_cast<double>(s.count - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(lo + 1, s.count - 1);
        const double frac = pos - static_cast<double>(lo);
        return values[lo] + frac * (values[hi] - values[lo]);
    };
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    return s;
}

inline int64_t estimate_nominal_period_ns(const std::vector<int64_t>& sorted_ts,
                                          int64_t fallback_ns) {
    if (sorted_ts.size() < 2) return fallback_ns;
    std::vector<uint64_t> diffs;
    diffs.reserve(sorted_ts.size() - 1);
    for (size_t i = 1; i < sorted_ts.size(); ++i) {
        if (sorted_ts[i] > sorted_ts[i - 1]) {
            diffs.push_back(robo_sync::detail::safe_abs_diff(sorted_ts[i], sorted_ts[i - 1]));
        }
    }
    if (diffs.empty()) return fallback_ns;
    std::sort(diffs.begin(), diffs.end());
    const uint64_t median_ns = diffs[diffs.size() / 2];
    if (median_ns == 0 || median_ns > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return fallback_ns;
    }
    return static_cast<int64_t>(median_ns);
}

struct StreamQaMetrics {
    std::string stream_name;
    int64_t nominal_period_ns = 0;
    size_t total_samples = 0;
    size_t valid_intervals = 0;
    bool is_monotonic = true;
    size_t backward_jumps = 0;
    size_t duplicates = 0;
    double actual_freq_hz = 0.0;
    double mean_interval_ms = 0.0;
    double rms_deviation_ms = 0.0; // RMS(interval - nominal_period)
    double max_deviation_ms = 0.0;
    size_t estimated_dropped_frames = 0;
    size_t drop_gap_count = 0;
    double peak_sliding_drop_rate = 0.0;
    bool a06_applied = false;
    size_t a06_dropped_late = 0;
    size_t a06_dropped_overflow = 0;
    size_t post_a06_samples = 0;
};

template <typename T, typename Proj = robo_sync::detail::DefaultTimestampProj>
StreamQaMetrics analyze_stream_qa_and_recover(const std::string& name,
                                              std::vector<T>& samples,
                                              int64_t nominal_period_ns,
                                              int64_t drop_tolerance_ns,
                                              int64_t reorder_max_delay_ns,
                                              size_t sliding_window_size = 50,
                                              Proj proj = {}) {
    StreamQaMetrics m;
    m.stream_name = name;
    m.nominal_period_ns = nominal_period_ns;

    const TemporalQualityAnalyzer qa(nominal_period_ns, drop_tolerance_ns);
    const auto rep = qa.analyze(samples, proj);
    m.total_samples = rep.total_samples;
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

    // A06 recovery if raw stream has backward jumps
    if (!rep.is_monotonic && !samples.empty()) {
        m.a06_applied = true;
        BoundedReorderBuffer<T, Proj> buf(reorder_max_delay_ns, proj);
        std::vector<T> recovered;
        recovered.reserve(samples.size());
        for (auto& s : samples) {
            buf.push_and_pop(std::move(s), recovered);
        }
        buf.flush(recovered);
        m.a06_dropped_late = buf.dropped_late_frames();
        m.a06_dropped_overflow = buf.dropped_overflow_frames();
        samples = std::move(recovered);
    }
    m.post_a06_samples = samples.size();

    // A05 sliding window peak drop rate on real consecutive positive intervals
    SlidingWindowStats sw(sliding_window_size);
    const uint64_t drop_threshold =
        static_cast<uint64_t>(nominal_period_ns) + static_cast<uint64_t>(drop_tolerance_ns);
    for (size_t i = 1; i < samples.size(); ++i) {
        const int64_t prev_ts = proj(samples[i - 1]);
        const int64_t curr_ts = proj(samples[i]);
        if (curr_ts <= prev_ts) continue;
        const uint64_t dt = robo_sync::detail::safe_abs_diff(curr_ts, prev_ts);
        sw.push_interval(dt, dt > drop_threshold);
        if (sw.local_drop_rate() > m.peak_sliding_drop_rate) {
            m.peak_sliding_drop_rate = sw.local_drop_rate();
        }
    }
    return m;
}

struct SyncBenchmarkMetrics {
    bool parity_ok = false;
    size_t ref_count = 0;
    size_t query_count = 0;
    int64_t tolerance_ns = 0;
    size_t runs = 0;
    double b01_median_ms = 0.0;
    double b02_median_ms = 0.0;
    double b03_median_ms = 0.0;
    double speedup_b02_vs_b01 = 0.0;
    double speedup_b03_vs_b01 = 0.0;
};

inline SyncBenchmarkMetrics benchmark_b01_b02_b03(const std::vector<int64_t>& sorted_refs,
                                                  const std::vector<int64_t>& sorted_queries,
                                                  int64_t tolerance_ns,
                                                  size_t timed_runs = 5) {
    SyncBenchmarkMetrics bm;
    bm.ref_count = sorted_refs.size();
    bm.query_count = sorted_queries.size();
    bm.tolerance_ns = tolerance_ns;
    bm.runs = std::max<size_t>(1, timed_runs);

    const LinearNearestNeighborMatcher b01(tolerance_ns);
    const BinarySearchNearestNeighborMatcher b02_b03(tolerance_ns);

    // Warmup & exact parity check
    std::vector<MatchResult> r1(sorted_queries.size());
    std::vector<MatchResult> r2(sorted_queries.size());
    for (size_t i = 0; i < sorted_queries.size(); ++i) {
        r1[i] = b01.find_closest(sorted_refs, sorted_queries[i]);
        r2[i] = b02_b03.find_closest(sorted_refs, sorted_queries[i]);
    }
    const auto r3 = b02_b03.match_sorted_batch(sorted_refs, sorted_queries);

    bm.parity_ok = (r1.size() == r3.size());
    for (size_t i = 0; bm.parity_ok && i < r3.size(); ++i) {
        if (r1[i].is_valid != r2[i].is_valid || r1[i].is_valid != r3[i].is_valid) {
            bm.parity_ok = false;
        } else if (r1[i].is_valid &&
                   (r1[i].matched_index != r2[i].matched_index ||
                    r1[i].matched_index != r3[i].matched_index ||
                    r1[i].exact_abs_diff_ns != r2[i].exact_abs_diff_ns ||
                    r1[i].exact_abs_diff_ns != r3[i].exact_abs_diff_ns)) {
            bm.parity_ok = false;
        }
    }

    auto median_ms = [](std::vector<double>& times) {
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    // For very large sequences (> 100k * 3k), bound B01 timing iterations so it stays responsive
    const size_t b01_runs = (sorted_refs.size() * sorted_queries.size() > 20'000'000ULL) ? 1 : bm.runs;
    std::vector<double> t1, t2, t3;
    t1.reserve(b01_runs);
    t2.reserve(bm.runs);
    t3.reserve(bm.runs);

    volatile size_t sink = 0;
    for (size_t r = 0; r < b01_runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        size_t valid = 0;
        for (int64_t q : sorted_queries) {
            if (b01.find_closest(sorted_refs, q).is_valid) ++valid;
        }
        const auto end = std::chrono::steady_clock::now();
        sink += valid;
        t1.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    for (size_t r = 0; r < bm.runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        size_t valid = 0;
        for (int64_t q : sorted_queries) {
            if (b02_b03.find_closest(sorted_refs, q).is_valid) ++valid;
        }
        const auto end = std::chrono::steady_clock::now();
        sink += valid;
        t2.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    for (size_t r = 0; r < bm.runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        const auto batch = b02_b03.match_sorted_batch(sorted_refs, sorted_queries);
        const auto end = std::chrono::steady_clock::now();
        sink += batch.size();
        t3.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    (void)sink;

    bm.b01_median_ms = median_ms(t1);
    bm.b02_median_ms = median_ms(t2);
    bm.b03_median_ms = median_ms(t3);
    bm.speedup_b02_vs_b01 = bm.b02_median_ms > 0.0 ? bm.b01_median_ms / bm.b02_median_ms : 0.0;
    bm.speedup_b03_vs_b01 = bm.b03_median_ms > 0.0 ? bm.b01_median_ms / bm.b03_median_ms : 0.0;
    return bm;
}

struct ImuWindowMetrics {
    size_t window_count = 0;
    size_t min_imu = 0;
    double median_imu = 0.0;
    double mean_imu = 0.0;
    size_t max_imu = 0;
    size_t total_imu_covered = 0;
    size_t expected_min_per_window = 0;
    size_t underfilled_windows = 0;
};

// B05 half-open inter-frame IMU window [t_cam[i], t_cam[i+1]) so boundary IMU frames are never double-counted.
inline ImuWindowMetrics analyze_b05_half_open_imu_windows(const std::vector<int64_t>& cam_ts,
                                                          const std::vector<int64_t>& imu_ts,
                                                          size_t expected_min_per_window = 10) {
    ImuWindowMetrics wm;
    wm.expected_min_per_window = expected_min_per_window;
    if (cam_ts.size() < 2 || imu_ts.empty()) return wm;

    const TimeWindowMatcher b05;
    std::vector<double> counts;
    counts.reserve(cam_ts.size() - 1);
    wm.min_imu = std::numeric_limits<size_t>::max();

    for (size_t i = 0; i + 1 < cam_ts.size(); ++i) {
        const int64_t t_start = cam_ts[i];
        const int64_t t_end = cam_ts[i + 1];
        size_t c = 0;
        if (t_end > t_start) {
            const int64_t right_off = (t_end - t_start) - 1;
            const auto win = b05.find_window(imu_ts, t_start, 0, right_off);
            c = static_cast<size_t>(std::distance(win.first, win.second));
        }
        counts.push_back(static_cast<double>(c));
        wm.total_imu_covered += c;
        if (c < wm.min_imu) wm.min_imu = c;
        if (c > wm.max_imu) wm.max_imu = c;
        if (c < expected_min_per_window) ++wm.underfilled_windows;
    }

    const auto dist = compute_distribution_stats(counts);
    wm.window_count = counts.size();
    wm.median_imu = dist.p50;
    wm.mean_imu = dist.mean;
    return wm;
}

struct ClockPerturbationCase {
    std::string name;
    std::string method; // "C01" or "C02/C03"
    double injected_offset_ms = 0.0;
    double recovered_offset_ms = 0.0;
    double offset_error_ms = 0.0;
    double injected_drift_ppm = 0.0;
    double recovered_drift_ppm = 0.0;
    double drift_error_ppm = 0.0;
    double injected_noise_std_ms = 0.0;
    double pre_calib_rmse_ms = 0.0;
    double train_rmse_ms = 0.0;
    double val_rmse_ms = 0.0;
    double val_max_error_ms = 0.0;
    size_t train_count = 0;
    size_t val_count = 0;
};

// Experiment B: Controllable perturbation recovery on known ground-truth timestamp pairs
// t'_i = t0 + round((1 + drift_ppm * 1e-6) * (t_i - t0)) + offset_ns + noise_i
// Model fitted: master = slope * slave + b_local (so slope_true = 1 / (1 + drift_ppm * 1e-6))
inline ClockPerturbationCase run_clock_perturbation_experiment(
    const std::string& name,
    const std::vector<int64_t>& master_ts,
    double injected_offset_ms,
    double injected_drift_ppm,
    bool use_c01_only = false,
    double noise_std_ms = 0.0,
    uint64_t noise_seed = 42ULL) {
    if (!std::isfinite(noise_std_ms) || noise_std_ms < 0.0) {
        throw std::invalid_argument("noise_std_ms must be finite and non-negative");
    }
    ClockPerturbationCase res;
    res.name = name;
    res.method = use_c01_only ? "C01" : "C02/C03";
    res.injected_offset_ms = injected_offset_ms;
    res.injected_drift_ppm = injected_drift_ppm;
    res.injected_noise_std_ms = noise_std_ms;
    if (master_ts.size() < 10) return res;

    const int64_t t0 = master_ts.front();
    const int64_t offset_ns = static_cast<int64_t>(std::llround(injected_offset_ms * 1'000'000.0));
    const long double slave_rate = 1.0L + static_cast<long double>(injected_drift_ppm) * 1e-6L;

    std::mt19937_64 rng(noise_seed);
    std::normal_distribution<double> noise_dist(0.0, noise_std_ms * 1'000'000.0);

    // Synthesize slave timestamps from known correspondence (preserving real master jitter!)
    std::vector<int64_t> slave_ts;
    slave_ts.reserve(master_ts.size());
    long double pre_sq_sum = 0.0L;
    for (int64_t m : master_ts) {
        const long double dt = static_cast<long double>(m - t0);
        const int64_t jitter_ns =
            (noise_std_ms > 0.0) ? static_cast<int64_t>(std::llround(noise_dist(rng))) : 0;
        const int64_t s =
            t0 + static_cast<int64_t>(std::llround(slave_rate * dt)) + offset_ns + jitter_ns;
        slave_ts.push_back(s);
        const long double diff_ms = static_cast<long double>(s - m) / 1'000'000.0L;
        pre_sq_sum += diff_ms * diff_ms;
    }
    res.pre_calib_rmse_ms =
        static_cast<double>(std::sqrt(pre_sq_sum / static_cast<long double>(master_ts.size())));

    const size_t split = (master_ts.size() * 7) / 10; // 70% train / 30% independent extrapolation val
    res.train_count = split;
    res.val_count = master_ts.size() - split;

    if (use_c01_only) {
        // Estimate fixed offset on train set and apply C01 on validation set
        long double sum_diff_ns = 0.0L;
        for (size_t i = 0; i < split; ++i) {
            sum_diff_ns += static_cast<long double>(slave_ts[i] - master_ts[i]);
        }
        const int64_t est_offset_ns =
            static_cast<int64_t>(std::llround(sum_diff_ns / static_cast<long double>(split)));
        res.recovered_offset_ms = static_cast<double>(est_offset_ns) / 1'000'000.0;
        res.offset_error_ms = std::abs(res.recovered_offset_ms - injected_offset_ms);
        res.recovered_drift_ppm = 0.0;
        res.drift_error_ppm = std::abs(injected_drift_ppm);

        long double train_sq = 0.0L, val_sq = 0.0L;
        double val_max = 0.0;
        for (size_t i = 0; i < master_ts.size(); ++i) {
            const int64_t mapped = apply_fixed_offset(slave_ts[i], -est_offset_ns);
            const double err_ms =
                static_cast<double>(robo_sync::detail::safe_abs_diff(mapped, master_ts[i])) / 1e6;
            if (i < split) {
                train_sq += static_cast<long double>(err_ms) * err_ms;
            } else {
                val_sq += static_cast<long double>(err_ms) * err_ms;
                val_max = std::max(val_max, err_ms);
            }
        }
        res.train_rmse_ms = static_cast<double>(std::sqrt(train_sq / static_cast<long double>(split)));
        res.val_rmse_ms =
            static_cast<double>(std::sqrt(val_sq / static_cast<long double>(res.val_count)));
        res.val_max_error_ms = val_max;
        return res;
    }

    // Fit C02 on [0, split) using local-anchor-safe LinearClockCalibrator
    std::vector<int64_t> train_slave(slave_ts.begin(), slave_ts.begin() + static_cast<std::ptrdiff_t>(split));
    std::vector<int64_t> train_master(master_ts.begin(), master_ts.begin() + static_cast<std::ptrdiff_t>(split));
    LinearClockCalibrator cal;
    const auto fit = cal.fit(train_slave, train_master);

    // Since slave - t0 = slave_rate * (master - t0) + offset_ns,
    // master - t0 = (1 / slave_rate) * (slave - t0 - offset_ns).
    // Recovered slave_rate = 1 / fit.slope, recovered local offset at t0:
    // transform(t0 + offset_ns) == t0 => offset_recovered = (t0 - transform(t0)) / fit.slope.
    const long double rec_slave_rate = 1.0L / static_cast<long double>(fit.slope);
    res.recovered_drift_ppm = static_cast<double>((rec_slave_rate - 1.0L) * 1e6L);
    res.drift_error_ppm = std::abs(res.recovered_drift_ppm - injected_drift_ppm);

    const int64_t mapped_t0 = cal.transform(t0);
    const long double local_b_ns = static_cast<long double>(mapped_t0 - t0);
    const long double rec_offset_ns = -local_b_ns / static_cast<long double>(fit.slope);
    res.recovered_offset_ms = static_cast<double>(rec_offset_ns / 1'000'000.0L);
    res.offset_error_ms = std::abs(res.recovered_offset_ms - injected_offset_ms);
    res.train_rmse_ms = fit.rmse_ms;

    // Independent validation set [split, N) extrapolation check
    long double val_sq = 0.0L;
    double val_max = 0.0;
    for (size_t i = split; i < master_ts.size(); ++i) {
        const int64_t mapped = cal.transform(slave_ts[i]);
        const double err_ms =
            static_cast<double>(robo_sync::detail::safe_abs_diff(mapped, master_ts[i])) / 1e6;
        val_sq += static_cast<long double>(err_ms) * err_ms;
        val_max = std::max(val_max, err_ms);
    }
    res.val_rmse_ms =
        static_cast<double>(std::sqrt(val_sq / static_cast<long double>(res.val_count)));
    res.val_max_error_ms = val_max;
    return res;
}

struct HoldoutPoseMetrics {
    bool position_available = false;
    bool orientation_available = false;
    int64_t max_gap_ns = 0;
    size_t fold_a_evaluated = 0;
    size_t fold_b_evaluated = 0;
    size_t total_evaluated = 0;
    size_t valid_position_samples = 0;
    size_t rejected_position_d05 = 0;
    size_t valid_orientation_samples = 0;
    size_t rejected_orientation_d05 = 0;
    DistributionStats position_error_mm;
    DistributionStats orientation_error_deg;
};

// Two-fold hold-out benchmark (Fold A: even->odd, Fold B: odd->even) on strictly two-sided bracketed samples.
inline HoldoutPoseMetrics run_two_fold_pose_holdout(const EurocGtStream& gt,
                                                    int64_t max_gap_ns) {
    HoldoutPoseMetrics hm;
    hm.position_available = gt.has_position;
    hm.orientation_available = gt.has_orientation;
    hm.max_gap_ns = max_gap_ns;
    if (gt.samples.size() < 5 || (!gt.has_position && !gt.has_orientation)) {
        return hm;
    }

    const TimeSeriesResampler resampler(max_gap_ns);
    std::vector<double> pos_errs_mm;
    std::vector<double> ori_errs_deg;

    auto eval_fold = [&](size_t source_parity, size_t& fold_eval_out) {
        std::vector<StampedSample<std::array<double, 3>>> pos_src;
        std::vector<StampedSample<Quaternion>> ori_src;
        std::vector<int64_t> query_ts;
        std::vector<size_t> query_orig_idx;

        for (size_t i = 0; i < gt.samples.size(); ++i) {
            if (i % 2 == source_parity) {
                if (gt.has_position) {
                    pos_src.push_back(StampedSample<std::array<double, 3>>{
                        gt.samples[i].timestamp_ns, gt.samples[i].data.position});
                }
                if (gt.has_orientation) {
                    ori_src.push_back(StampedSample<Quaternion>{
                        gt.samples[i].timestamp_ns, gt.samples[i].data.orientation});
                }
            }
        }
        if (gt.has_position && pos_src.size() < 2) return;
        if (gt.has_orientation && ori_src.size() < 2) return;

        const int64_t min_src_ts = gt.has_position ? pos_src.front().timestamp_ns : ori_src.front().timestamp_ns;
        const int64_t max_src_ts = gt.has_position ? pos_src.back().timestamp_ns : ori_src.back().timestamp_ns;

        for (size_t i = 0; i < gt.samples.size(); ++i) {
            if (i % 2 != source_parity) {
                const int64_t t = gt.samples[i].timestamp_ns;
                if (t > min_src_ts && t < max_src_ts) {
                    query_ts.push_back(t);
                    query_orig_idx.push_back(i);
                }
            }
        }
        fold_eval_out = query_ts.size();
        hm.total_evaluated += query_ts.size();

        if (gt.has_position) {
            const auto res = resampler.resample(pos_src, query_ts, ResampleMode::Linear);
            for (size_t k = 0; k < res.size(); ++k) {
                if (!res[k].is_valid) {
                    ++hm.rejected_position_d05;
                    continue;
                }
                ++hm.valid_position_samples;
                const auto& gt_p = gt.samples[query_orig_idx[k]].data.position;
                const double dx = res[k].value[0] - gt_p[0];
                const double dy = res[k].value[1] - gt_p[1];
                const double dz = res[k].value[2] - gt_p[2];
                pos_errs_mm.push_back(std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0);
            }
        }
        if (gt.has_orientation) {
            const auto res = resampler.resample(ori_src, query_ts, ResampleMode::Slerp);
            for (size_t k = 0; k < res.size(); ++k) {
                if (!res[k].is_valid) {
                    ++hm.rejected_orientation_d05;
                    continue;
                }
                ++hm.valid_orientation_samples;
                const Quaternion q_hat = res[k].value.normalized();
                const Quaternion q_gt = gt.samples[query_orig_idx[k]].data.orientation.normalized();
                const double dot = std::min(1.0, std::max(0.0, std::abs(Quaternion::dot(q_hat, q_gt))));
                ori_errs_deg.push_back(2.0 * std::acos(dot) * kRadToDeg);
            }
        }
    };

    eval_fold(0, hm.fold_a_evaluated);
    eval_fold(1, hm.fold_b_evaluated);

    hm.position_error_mm = compute_distribution_stats(std::move(pos_errs_mm));
    hm.orientation_error_deg = compute_distribution_stats(std::move(ori_errs_deg));
    return hm;
}

} // namespace robo_sync::adapters
