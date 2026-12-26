#include "include/adapters/euroc_loader.hpp"
#include "include/adapters/euroc_metrics.hpp"
#include "include/calib/clock_calibration.hpp"
#include "include/calib/resampler.hpp"
#include "include/sync/multi_stream_matcher.hpp"
#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace robo_sync;
using namespace robo_sync::adapters;

const char* quality_to_str(ResampleQuality q) {
    switch (q) {
        case ResampleQuality::RAW: return "RAW";
        case ResampleQuality::INTERPOLATED: return "INTERPOLATED";
        case ResampleQuality::ZOH: return "ZOH";
        case ResampleQuality::INVALID_GAP: return "INVALID_GAP";
    }
    return "INVALID_GAP";
}

std::string fmt_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

void write_dist_json(std::ostream& out, const DistributionStats& d) {
    out << "{\"count\":" << d.count
        << ",\"mean\":" << fmt_double(d.mean)
        << ",\"p50\":" << fmt_double(d.p50)
        << ",\"p95\":" << fmt_double(d.p95)
        << ",\"p99\":" << fmt_double(d.p99)
        << ",\"max\":" << fmt_double(d.max_val)
        << ",\"rmse\":" << fmt_double(d.rmse) << "}";
}

void write_stream_qa_json(std::ostream& out, const StreamQaMetrics& q) {
    out << "{\"stream_name\":\"" << escape_json(q.stream_name) << "\""
        << ",\"nominal_period_ms\":" << fmt_double(static_cast<double>(q.nominal_period_ns) / 1e6)
        << ",\"total_samples\":" << q.total_samples
        << ",\"valid_intervals\":" << q.valid_intervals
        << ",\"is_monotonic\":" << (q.is_monotonic ? "true" : "false")
        << ",\"backward_jumps\":" << q.backward_jumps
        << ",\"duplicates\":" << q.duplicates
        << ",\"actual_freq_hz\":" << fmt_double(q.actual_freq_hz)
        << ",\"mean_interval_ms\":" << fmt_double(q.mean_interval_ms)
        << ",\"rms_deviation_ms\":" << fmt_double(q.rms_deviation_ms)
        << ",\"max_deviation_ms\":" << fmt_double(q.max_deviation_ms)
        << ",\"estimated_dropped_frames\":" << q.estimated_dropped_frames
        << ",\"drop_gap_count\":" << q.drop_gap_count
        << ",\"peak_sliding_drop_rate\":" << fmt_double(q.peak_sliding_drop_rate)
        << ",\"a06_applied\":" << (q.a06_applied ? "true" : "false")
        << ",\"a06_dropped_late\":" << q.a06_dropped_late
        << ",\"a06_dropped_overflow\":" << q.a06_dropped_overflow
        << ",\"post_a06_samples\":" << q.post_a06_samples << "}";
}

void write_perturb_json(std::ostream& out, const ClockPerturbationCase& c) {
    out << "{\"name\":\"" << escape_json(c.name) << "\""
        << ",\"method\":\"" << escape_json(c.method) << "\""
        << ",\"injected_offset_ms\":" << fmt_double(c.injected_offset_ms)
        << ",\"recovered_offset_ms\":" << fmt_double(c.recovered_offset_ms)
        << ",\"offset_error_ms\":" << fmt_double(c.offset_error_ms)
        << ",\"injected_drift_ppm\":" << fmt_double(c.injected_drift_ppm)
        << ",\"recovered_drift_ppm\":" << fmt_double(c.recovered_drift_ppm)
        << ",\"drift_error_ppm\":" << fmt_double(c.drift_error_ppm)
        << ",\"injected_noise_std_ms\":" << fmt_double(c.injected_noise_std_ms)
        << ",\"pre_calib_rmse_ms\":" << fmt_double(c.pre_calib_rmse_ms)
        << ",\"train_rmse_ms\":" << fmt_double(c.train_rmse_ms)
        << ",\"val_rmse_ms\":" << fmt_double(c.val_rmse_ms)
        << ",\"val_max_error_ms\":" << fmt_double(c.val_max_error_ms)
        << ",\"train_count\":" << c.train_count
        << ",\"val_count\":" << c.val_count << "}";
}

struct CliOptions {
    std::filesystem::path mav0_dir;
    std::filesystem::path out_pipeline_json;
    std::filesystem::path out_metrics_json;
    std::string sequence_name = "euroc";
    double sync_tol_ms = 10.0;
    double max_gap_ms = 25.0;
    double inject_offset_ms = 35.0;
    double inject_drift_ppm = 250.0;
    size_t bench_runs = 5;
};

CliOptions parse_args(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
            return argv[++i];
        };
        if (a == "--mav0") opt.mav0_dir = need_val(a);
        else if (a == "--out-pipeline") opt.out_pipeline_json = need_val(a);
        else if (a == "--out-metrics") opt.out_metrics_json = need_val(a);
        else if (a == "--sequence") opt.sequence_name = need_val(a);
        else if (a == "--sync-tol-ms") opt.sync_tol_ms = std::stod(need_val(a));
        else if (a == "--max-gap-ms") opt.max_gap_ms = std::stod(need_val(a));
        else if (a == "--inject-offset-ms") opt.inject_offset_ms = std::stod(need_val(a));
        else if (a == "--inject-drift-ppm") opt.inject_drift_ppm = std::stod(need_val(a));
        else if (a == "--bench-runs") opt.bench_runs = static_cast<size_t>(std::stoul(need_val(a)));
        else throw std::invalid_argument("unknown argument: " + a);
    }
    if (opt.mav0_dir.empty()) {
        throw std::invalid_argument("--mav0 <path/to/mav0> is required");
    }
    if (opt.out_pipeline_json.empty()) {
        throw std::invalid_argument("--out-pipeline <path/to/pipeline.json> is required");
    }
    if (opt.out_metrics_json.empty()) {
        throw std::invalid_argument("--out-metrics <path/to/metrics.json> is required");
    }
    if (!std::isfinite(opt.sync_tol_ms) || opt.sync_tol_ms < 0.0 ||
        !std::isfinite(opt.max_gap_ms) || opt.max_gap_ms < 0.0 ||
        !std::isfinite(opt.inject_offset_ms) || !std::isfinite(opt.inject_drift_ppm)) {
        throw std::invalid_argument("numeric tolerances/injection parameters must be finite");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto opt = parse_args(argc, argv);
        auto ds = load_euroc_mav0(opt.mav0_dir);

        const int64_t sync_tol_ns = static_cast<int64_t>(std::llround(opt.sync_tol_ms * 1e6));
        const int64_t max_gap_ns = static_cast<int64_t>(std::llround(opt.max_gap_ms * 1e6));

        // 1. A01-A06 Stream QA + A06 recovery if needed
        auto cam_proj = [](const EurocCameraFrame& f) { return f.timestamp_ns; };
        const auto qa_cam0 = analyze_stream_qa_and_recover(
            "cam0", ds.cam0, 50 * kNsPerMs, 25 * kNsPerMs, 100 * kNsPerMs, 50, cam_proj);

        StreamQaMetrics qa_cam1;
        if (ds.has_cam1) {
            qa_cam1 = analyze_stream_qa_and_recover(
                "cam1", ds.cam1, 50 * kNsPerMs, 25 * kNsPerMs, 100 * kNsPerMs, 50, cam_proj);
        }

        const auto qa_imu0 = analyze_stream_qa_and_recover(
            "imu0", ds.imu0, 5 * kNsPerMs, 2'500'000LL, 25 * kNsPerMs, 50);

        StreamQaMetrics qa_gt;
        if (ds.has_gt) {
            std::vector<int64_t> gt_raw_ts;
            gt_raw_ts.reserve(ds.gt.samples.size());
            for (const auto& s : ds.gt.samples) gt_raw_ts.push_back(s.timestamp_ns);
            const int64_t gt_nom_ns = estimate_nominal_period_ns(gt_raw_ts, 5 * kNsPerMs);
            qa_gt = analyze_stream_qa_and_recover(
                ds.gt.source_name, ds.gt.samples, gt_nom_ns, gt_nom_ns / 2, 50 * kNsPerMs, 50);
        }

        // Extract sorted timestamp vectors post-A06
        std::vector<int64_t> cam0_ts;
        cam0_ts.reserve(ds.cam0.size());
        for (const auto& f : ds.cam0) cam0_ts.push_back(f.timestamp_ns);

        std::vector<int64_t> cam1_ts;
        if (ds.has_cam1) {
            cam1_ts.reserve(ds.cam1.size());
            for (const auto& f : ds.cam1) cam1_ts.push_back(f.timestamp_ns);
        }

        std::vector<int64_t> imu_ts;
        imu_ts.reserve(ds.imu0.size());
        for (const auto& s : ds.imu0) imu_ts.push_back(s.timestamp_ns);

        std::vector<int64_t> gt_ts;
        if (ds.has_gt) {
            gt_ts.reserve(ds.gt.samples.size());
            for (const auto& s : ds.gt.samples) gt_ts.push_back(s.timestamp_ns);
        }

        // 2. B01/B02/B03 fair benchmark + pairwise sync + B05 half-open IMU window + B06 stereo + B07 dual coverage
        const auto b01_b03_bench = benchmark_b01_b02_b03(imu_ts, cam0_ts, sync_tol_ns, opt.bench_runs);

        const BinarySearchNearestNeighborMatcher b03_matcher(sync_tol_ns);
        const auto cam0_imu_matches = b03_matcher.match_sorted_batch(imu_ts, cam0_ts);
        std::vector<double> cam0_imu_errs_ms;
        for (const auto& m : cam0_imu_matches) {
            if (m.is_valid) cam0_imu_errs_ms.push_back(static_cast<double>(m.exact_abs_diff_ns) / 1e6);
        }
        const auto cam0_imu_dist = compute_distribution_stats(cam0_imu_errs_ms);

        DistributionStats stereo_b03_dist;
        size_t stereo_b06_matched = 0;
        if (ds.has_cam1 && !cam1_ts.empty()) {
            const auto st_b03 = b03_matcher.match_sorted_batch(cam1_ts, cam0_ts);
            std::vector<double> st_errs;
            for (const auto& m : st_b03) {
                if (m.is_valid) st_errs.push_back(static_cast<double>(m.exact_abs_diff_ns) / 1e6);
            }
            stereo_b03_dist = compute_distribution_stats(st_errs);

            const OneToOneBatchMatcher b06(sync_tol_ns);
            const auto st_b06 = b06.match(cam1_ts, cam0_ts);
            for (const auto& m : st_b06) {
                if (m.is_valid) ++stereo_b06_matched;
            }
        }

        const auto b05_imu_win = analyze_b05_half_open_imu_windows(cam0_ts, imu_ts, 10);

        // Camera-anchored coverage (allowing IMU/GT reuse) vs B07 StrictAllAdvance + MaxCardinality
        const auto cam0_gt_matches = ds.has_gt
            ? b03_matcher.match_sorted_batch(gt_ts, cam0_ts)
            : std::vector<MatchResult>{};
        size_t cam_anchored_imu_ok = 0;
        size_t cam_anchored_gt_ok = 0;
        size_t cam_anchored_joint_ok = 0;
        for (size_t i = 0; i < cam0_ts.size(); ++i) {
            const bool imu_ok = cam0_imu_matches[i].is_valid;
            const bool gt_ok = ds.has_gt ? cam0_gt_matches[i].is_valid : true;
            if (imu_ok) ++cam_anchored_imu_ok;
            if (ds.has_gt && gt_ok) ++cam_anchored_gt_ok;
            if (imu_ok && gt_ok) ++cam_anchored_joint_ok;
        }
        const double cam_den = cam0_ts.empty() ? 1.0 : static_cast<double>(cam0_ts.size());
        const double cam_anchored_imu_cov = static_cast<double>(cam_anchored_imu_ok) / cam_den;
        const double cam_anchored_gt_cov = ds.has_gt ? static_cast<double>(cam_anchored_gt_ok) / cam_den : 0.0;
        const double cam_anchored_joint_cov = static_cast<double>(cam_anchored_joint_ok) / cam_den;

        const MultiStreamSpanMatcher b07(sync_tol_ns);
        std::vector<std::vector<int64_t>> b07_streams = {cam0_ts, imu_ts};
        if (ds.has_gt) b07_streams.push_back(gt_ts);
        const auto b07_matches = b07.match(
            b07_streams, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::MaxCardinality);
        std::vector<double> b07_spans_ms;
        b07_spans_ms.reserve(b07_matches.size());
        for (const auto& m : b07_matches) {
            b07_spans_ms.push_back(static_cast<double>(m.span_ns) / 1e6);
        }
        const auto b07_span_dist = compute_distribution_stats(b07_spans_ms);
        const double b07_strict_cov = static_cast<double>(b07_matches.size()) / cam_den;

        const auto b07_min_span_matches = b07.match(
            b07_streams, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::GreedyMinSpan);
        std::vector<double> b07_min_span_ms;
        b07_min_span_ms.reserve(b07_min_span_matches.size());
        for (const auto& m : b07_min_span_matches) {
            b07_min_span_ms.push_back(static_cast<double>(m.span_ns) / 1e6);
        }
        const auto b07_min_span_dist = compute_distribution_stats(b07_min_span_ms);
        const double b07_min_span_cov = static_cast<double>(b07_min_span_matches.size()) / cam_den;

        // 3. C01-C03 Clock Experiments: Experiment A (pairing trend) + Experiment B (perturbation recovery)
        bool exp_a_available = false;
        size_t exp_a_pairs = 0;
        double exp_a_trend_ppm = 0.0;
        double exp_a_rmse_ms = 0.0;
        double exp_a_max_err_ms = 0.0;
        {
            std::vector<int64_t> pair_cam, pair_imu;
            for (size_t i = 0; i < cam0_ts.size(); ++i) {
                if (cam0_imu_matches[i].is_valid) {
                    pair_cam.push_back(cam0_ts[i]);
                    pair_imu.push_back(imu_ts[cam0_imu_matches[i].matched_index]);
                }
            }
            if (pair_cam.size() >= 2) {
                LinearClockCalibrator trend_cal;
                const auto fit = trend_cal.fit(pair_cam, pair_imu);
                exp_a_available = true;
                exp_a_pairs = fit.sample_count;
                exp_a_trend_ppm = fit.drift_ppm;
                exp_a_rmse_ms = fit.rmse_ms;
                exp_a_max_err_ms = fit.max_abs_error_ms;
            }
        }

        std::vector<ClockPerturbationCase> exp_b_cases;
        exp_b_cases.push_back(run_clock_perturbation_experiment(
            "fixed_offset_c01", imu_ts, 50.0, 0.0, true));
        exp_b_cases.push_back(run_clock_perturbation_experiment(
            "linear_drift_c02", imu_ts, 0.0, 250.0, false));
        exp_b_cases.push_back(run_clock_perturbation_experiment(
            "joint_configured", imu_ts, opt.inject_offset_ms, opt.inject_drift_ppm, false));
        exp_b_cases.push_back(run_clock_perturbation_experiment(
            "joint_negative", imu_ts, -25.0, -180.0, false));
        exp_b_cases.push_back(run_clock_perturbation_experiment(
            "joint_noisy_0p2ms", imu_ts, opt.inject_offset_ms, opt.inject_drift_ppm, false, 0.2, 20261226ULL));

        // 4. D01-D05 Hold-out Pose Benchmark + Unified Resampling onto cam0 target axis
        const HoldoutPoseMetrics holdout = ds.has_gt
            ? run_two_fold_pose_holdout(ds.gt, max_gap_ns)
            : HoldoutPoseMetrics{};

        const TimeSeriesResampler resampler(max_gap_ns);

        // Resample 6-axis IMU individually onto cam0 timeline (for per-axis E06/E07 in Python)
        auto make_imu_axis = [&](auto getter) {
            std::vector<StampedSample<double>> src;
            src.reserve(ds.imu0.size());
            for (const auto& s : ds.imu0) src.push_back({s.timestamp_ns, getter(s.data)});
            return resampler.resample(src, cam0_ts, ResampleMode::Linear);
        };
        const auto r_wx = make_imu_axis([](const EurocImuData& d) { return d.wx; });
        const auto r_wy = make_imu_axis([](const EurocImuData& d) { return d.wy; });
        const auto r_wz = make_imu_axis([](const EurocImuData& d) { return d.wz; });
        const auto r_ax = make_imu_axis([](const EurocImuData& d) { return d.ax; });
        const auto r_ay = make_imu_axis([](const EurocImuData& d) { return d.ay; });
        const auto r_az = make_imu_axis([](const EurocImuData& d) { return d.az; });

        std::vector<ResampledSample<std::array<double, 3>>> r_gt_pos;
        std::vector<ResampledSample<Quaternion>> r_gt_ori;
        std::vector<ResampledSample<std::array<double, 3>>> r_gt_vel;
        size_t gt_interp_valid = 0;
        if (ds.has_gt && ds.gt.has_position) {
            std::vector<StampedSample<std::array<double, 3>>> pos_src;
            pos_src.reserve(ds.gt.samples.size());
            for (const auto& s : ds.gt.samples) pos_src.push_back({s.timestamp_ns, s.data.position});
            r_gt_pos = resampler.resample(pos_src, cam0_ts, ResampleMode::Linear);
            for (const auto& r : r_gt_pos) {
                if (r.is_valid) ++gt_interp_valid;
            }
        }
        if (ds.has_gt && ds.gt.has_orientation) {
            std::vector<StampedSample<Quaternion>> ori_src;
            ori_src.reserve(ds.gt.samples.size());
            for (const auto& s : ds.gt.samples) ori_src.push_back({s.timestamp_ns, s.data.orientation});
            r_gt_ori = resampler.resample(ori_src, cam0_ts, ResampleMode::Slerp);
        }
        if (ds.has_gt && ds.gt.has_velocity) {
            std::vector<StampedSample<std::array<double, 3>>> vel_src;
            vel_src.reserve(ds.gt.samples.size());
            for (const auto& s : ds.gt.samples) vel_src.push_back({s.timestamp_ns, s.data.velocity});
            r_gt_vel = resampler.resample(vel_src, cam0_ts, ResampleMode::Linear);
        }
        const double gt_interp_cov = (ds.has_gt && ds.gt.has_position)
            ? static_cast<double>(gt_interp_valid) / cam_den
            : 0.0;

        // 5. Write pipeline.json (strict schema_version: 1 contract)
        std::filesystem::create_directories(opt.out_pipeline_json.parent_path());
        std::filesystem::create_directories(opt.out_metrics_json.parent_path());
        {
            std::ofstream out(opt.out_pipeline_json);
            if (!out) throw std::runtime_error("cannot write " + opt.out_pipeline_json.string());

            auto write_double_mod = [&](const std::string& name,
                                        const std::vector<ResampledSample<double>>& res,
                                        bool comma) {
                out << "    \"" << name << "\": {\"quality\":[";
                for (size_t i = 0; i < res.size(); ++i) {
                    if (i > 0) out << ",";
                    out << "\"" << quality_to_str(res[i].quality) << "\"";
                }
                out << "],\"values\":[";
                for (size_t i = 0; i < res.size(); ++i) {
                    if (i > 0) out << ",";
                    out << (res[i].is_valid ? fmt_double(res[i].value) : "null");
                }
                out << "]}" << (comma ? "," : "") << "\n";
            };

            out << "{\n";
            out << "  \"schema_version\": 1,\n";
            out << "  \"scenario\": \"" << escape_json(opt.sequence_name) << "\",\n";
            out << "  \"seed\": 0,\n";
            out << "  \"target_timestamps_ns\": [";
            for (size_t i = 0; i < cam0_ts.size(); ++i) {
                if (i > 0) out << ",";
                out << cam0_ts[i];
            }
            out << "],\n";

            out << "  \"camera_filenames\": [";
            for (size_t i = 0; i < ds.cam0.size(); ++i) {
                if (i > 0) out << ",";
                out << "\"" << escape_json(ds.cam0[i].filename) << "\"";
            }
            out << "],\n";

            out << "  \"modalities\": {\n";
            const bool has_gt_pos = !r_gt_pos.empty();
            const bool has_gt_ori = !r_gt_ori.empty();
            write_double_mod("imu_wx", r_wx, true);
            write_double_mod("imu_wy", r_wy, true);
            write_double_mod("imu_wz", r_wz, true);
            write_double_mod("imu_ax", r_ax, true);
            write_double_mod("imu_ay", r_ay, true);
            write_double_mod("imu_az", r_az, has_gt_pos || has_gt_ori);
            if (has_gt_pos) {
                out << "    \"gt_pos_norm\": {\"quality\":[";
                for (size_t i = 0; i < r_gt_pos.size(); ++i) {
                    if (i > 0) out << ",";
                    out << "\"" << quality_to_str(r_gt_pos[i].quality) << "\"";
                }
                out << "],\"values\":[";
                for (size_t i = 0; i < r_gt_pos.size(); ++i) {
                    if (i > 0) out << ",";
                    if (r_gt_pos[i].is_valid) {
                        const auto& p = r_gt_pos[i].value;
                        out << fmt_double(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
                    } else {
                        out << "null";
                    }
                }
                out << "]}" << (has_gt_ori ? "," : "") << "\n";
            }
            if (has_gt_ori) {
                out << "    \"gt_ori_w\": {\"quality\":[";
                for (size_t i = 0; i < r_gt_ori.size(); ++i) {
                    if (i > 0) out << ",";
                    out << "\"" << quality_to_str(r_gt_ori[i].quality) << "\"";
                }
                out << "],\"values\":[";
                for (size_t i = 0; i < r_gt_ori.size(); ++i) {
                    if (i > 0) out << ",";
                    out << (r_gt_ori[i].is_valid ? fmt_double(r_gt_ori[i].value.w) : "null");
                }
                out << "]}\n";
            }
            out << "  },\n";

            if (!r_gt_vel.empty()) {
                out << "  \"gt_velocities\": [";
                for (size_t i = 0; i < r_gt_vel.size(); ++i) {
                    if (i > 0) out << ",";
                    if (r_gt_vel[i].is_valid) {
                        const auto& v = r_gt_vel[i].value;
                        out << "[" << fmt_double(v[0]) << "," << fmt_double(v[1]) << ","
                            << fmt_double(v[2]) << "]";
                    } else {
                        out << "null";
                    }
                }
                out << "],\n";
            }

            out << "  \"qa\": {"
                << "\"total_samples\":" << qa_imu0.total_samples
                << ",\"is_monotonic\":" << (qa_imu0.is_monotonic ? "true" : "false")
                << ",\"backward_jumps\":" << qa_imu0.backward_jumps
                << ",\"duplicates\":" << qa_imu0.duplicates
                << ",\"actual_freq_hz\":" << fmt_double(qa_imu0.actual_freq_hz)
                << ",\"jitter_std_ms\":" << fmt_double(qa_imu0.rms_deviation_ms)
                << ",\"estimated_dropped_frames\":" << qa_imu0.estimated_dropped_frames
                << ",\"drop_gap_count\":" << qa_imu0.drop_gap_count << "},\n";

            out << "  \"calibration\": {"
                << "\"applied\":false"
                << ",\"slope\":1.0"
                << ",\"drift_ppm\":0.0"
                << ",\"rmse_ms\":0.0},\n";

            out << "  \"sync\": {"
                << "\"matched_count\":" << b07_matches.size()
                << ",\"match_rate\":" << fmt_double(b07_strict_cov)
                << ",\"p99_error_ms\":" << fmt_double(b07_span_dist.p99)
                << ",\"max_error_ms\":" << fmt_double(b07_span_dist.max_val)
                << ",\"multi_stream_groups\":" << b07_matches.size() << "}\n";
            out << "}\n";
        }

        // 6. Write metrics.json (detailed EuRoC quantitative diagnostics + run config)
        {
            std::ofstream out(opt.out_metrics_json);
            if (!out) throw std::runtime_error("cannot write " + opt.out_metrics_json.string());

            out << "{\n";
            out << "  \"version\": \"v0.8.1\",\n";
            out << "  \"sequence\": \"" << escape_json(opt.sequence_name) << "\",\n";
            out << "  \"mav0_dir\": \"" << escape_json(opt.mav0_dir.string()) << "\",\n";
            out << "  \"config\": {"
                << "\"sync_tol_ms\":" << fmt_double(opt.sync_tol_ms)
                << ",\"max_gap_ms\":" << fmt_double(opt.max_gap_ms)
                << ",\"inject_offset_ms\":" << fmt_double(opt.inject_offset_ms)
                << ",\"inject_drift_ppm\":" << fmt_double(opt.inject_drift_ppm)
                << ",\"bench_runs\":" << opt.bench_runs << "},\n";

            out << "  \"streams_qa\": [\n    ";
            write_stream_qa_json(out, qa_cam0);
            if (ds.has_cam1) {
                out << ",\n    ";
                write_stream_qa_json(out, qa_cam1);
            }
            out << ",\n    ";
            write_stream_qa_json(out, qa_imu0);
            if (ds.has_gt) {
                out << ",\n    ";
                write_stream_qa_json(out, qa_gt);
            }
            out << "\n  ],\n";

            out << "  \"sync\": {\n";
            out << "    \"b01_b02_b03_benchmark\": {"
                << "\"parity_ok\":" << (b01_b03_bench.parity_ok ? "true" : "false")
                << ",\"ref_count\":" << b01_b03_bench.ref_count
                << ",\"query_count\":" << b01_b03_bench.query_count
                << ",\"tolerance_ms\":" << fmt_double(opt.sync_tol_ms)
                << ",\"runs\":" << b01_b03_bench.runs
                << ",\"b01_median_ms\":" << fmt_double(b01_b03_bench.b01_median_ms)
                << ",\"b02_median_ms\":" << fmt_double(b01_b03_bench.b02_median_ms)
                << ",\"b03_median_ms\":" << fmt_double(b01_b03_bench.b03_median_ms)
                << ",\"speedup_b02_vs_b01\":" << fmt_double(b01_b03_bench.speedup_b02_vs_b01)
                << ",\"speedup_b03_vs_b01\":" << fmt_double(b01_b03_bench.speedup_b03_vs_b01) << "},\n";
            out << "    \"cam0_imu_nearest_ms\": ";
            write_dist_json(out, cam0_imu_dist);
            out << ",\n";
            out << "    \"stereo_available\": " << (ds.has_cam1 ? "true" : "false") << ",\n";
            out << "    \"stereo_b03_ms\": ";
            write_dist_json(out, stereo_b03_dist);
            out << ",\n";
            out << "    \"stereo_b06_matched\": " << stereo_b06_matched << ",\n";
            out << "    \"b05_half_open_imu_windows\": {"
                << "\"interval_type\":\"half_open_[t_i,t_i+1)\""
                << ",\"window_count\":" << b05_imu_win.window_count
                << ",\"min_imu\":" << b05_imu_win.min_imu
                << ",\"median_imu\":" << fmt_double(b05_imu_win.median_imu)
                << ",\"mean_imu\":" << fmt_double(b05_imu_win.mean_imu)
                << ",\"max_imu\":" << b05_imu_win.max_imu
                << ",\"total_imu_covered\":" << b05_imu_win.total_imu_covered
                << ",\"expected_min_per_window\":" << b05_imu_win.expected_min_per_window
                << ",\"underfilled_windows\":" << b05_imu_win.underfilled_windows << "},\n";
            out << "    \"b07_strict\": {"
                << "\"policy\":\"StrictAllAdvance+MaxCardinality\""
                << ",\"tolerance_ms\":" << fmt_double(opt.sync_tol_ms)
                << ",\"stream_count\":" << b07_streams.size()
                << ",\"matched_groups\":" << b07_matches.size()
                << ",\"denominator_cam0_frames\":" << cam0_ts.size()
                << ",\"coverage\":" << fmt_double(b07_strict_cov)
                << ",\"span_ms\":";
            write_dist_json(out, b07_span_dist);
            out << "},\n";
            out << "    \"b07_greedy_min_span\": {"
                << "\"policy\":\"StrictAllAdvance+GreedyMinSpan\""
                << ",\"tolerance_ms\":" << fmt_double(opt.sync_tol_ms)
                << ",\"stream_count\":" << b07_streams.size()
                << ",\"matched_groups\":" << b07_min_span_matches.size()
                << ",\"denominator_cam0_frames\":" << cam0_ts.size()
                << ",\"coverage\":" << fmt_double(b07_min_span_cov)
                << ",\"span_ms\":";
            write_dist_json(out, b07_min_span_dist);
            out << "},\n";
            out << "    \"camera_anchored\": {"
                << "\"imu_matched\":" << cam_anchored_imu_ok
                << ",\"imu_coverage\":" << fmt_double(cam_anchored_imu_cov)
                << ",\"gt_matched\":" << cam_anchored_gt_ok
                << ",\"gt_coverage\":" << fmt_double(cam_anchored_gt_cov)
                << ",\"joint_matched\":" << cam_anchored_joint_ok
                << ",\"joint_coverage\":" << fmt_double(cam_anchored_joint_cov)
                << ",\"gt_interpolation_valid\":" << gt_interp_valid
                << ",\"gt_interpolation_coverage\":" << fmt_double(gt_interp_cov) << "}\n";
            out << "  },\n";

            out << "  \"clock_experiments\": {\n";
            out << "    \"experiment_a_raw_pairing_trend\": {"
                << "\"available\":" << (exp_a_available ? "true" : "false")
                << ",\"interpretation\":\"timestamp_pairing_trend_not_hardware_drift\""
                << ",\"pair_count\":" << exp_a_pairs
                << ",\"trend_ppm\":" << fmt_double(exp_a_trend_ppm)
                << ",\"rmse_ms\":" << fmt_double(exp_a_rmse_ms)
                << ",\"max_abs_error_ms\":" << fmt_double(exp_a_max_err_ms) << "},\n";
            out << "    \"experiment_b_perturbation_recovery\": [\n";
            for (size_t i = 0; i < exp_b_cases.size(); ++i) {
                out << "      ";
                write_perturb_json(out, exp_b_cases[i]);
                out << (i + 1 < exp_b_cases.size() ? "," : "") << "\n";
            }
            out << "    ]\n";
            out << "  },\n";

            out << "  \"holdout_pose_interpolation\": {\n";
            out << "    \"protocol\": \"two_fold_cross_validation_even_odd_strictly_bracketed\",\n";
            out << "    \"scope_note\": \"measures downsampled interpolation consistency against original GT, not absolute physical trajectory accuracy\",\n";
            out << "    \"gt_source\": \"" << escape_json(ds.has_gt ? ds.gt.source_name : "none") << "\",\n";
            out << "    \"position_available\": " << (holdout.position_available ? "true" : "false") << ",\n";
            out << "    \"orientation_available\": " << (holdout.orientation_available ? "true" : "false") << ",\n";
            out << "    \"max_gap_ms\": " << fmt_double(opt.max_gap_ms) << ",\n";
            out << "    \"fold_a_evaluated\": " << holdout.fold_a_evaluated << ",\n";
            out << "    \"fold_b_evaluated\": " << holdout.fold_b_evaluated << ",\n";
            out << "    \"total_evaluated\": " << holdout.total_evaluated << ",\n";
            out << "    \"valid_position_samples\": " << holdout.valid_position_samples << ",\n";
            out << "    \"rejected_position_d05\": " << holdout.rejected_position_d05 << ",\n";
            out << "    \"valid_orientation_samples\": " << holdout.valid_orientation_samples << ",\n";
            out << "    \"rejected_orientation_d05\": " << holdout.rejected_orientation_d05 << ",\n";
            out << "    \"position_error_mm\": ";
            write_dist_json(out, holdout.position_error_mm);
            out << ",\n";
            out << "    \"orientation_error_deg\": ";
            write_dist_json(out, holdout.orientation_error_deg);
            out << "\n  }\n";
            out << "}\n";
        }

        std::cout << "EuRoC evaluation completed: sequence=" << opt.sequence_name
                  << ", cam0=" << cam0_ts.size()
                  << ", imu0=" << imu_ts.size()
                  << ", gt=" << gt_ts.size()
                  << ", b07_strict=" << b07_matches.size() << "/" << cam0_ts.size()
                  << ", parity=" << (b01_b03_bench.parity_ok ? "OK" : "FAIL") << '\n';
        return b01_b03_bench.parity_ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "[euroc_eval ERROR] " << ex.what() << '\n';
        return 1;
    }
}
