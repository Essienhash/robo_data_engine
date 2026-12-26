#include "include/calib/clock_calibration.hpp"
#include "include/calib/resampler.hpp"
#include "include/qa/reorder_buffer.hpp"
#include "include/qa/sliding_window_stats.hpp"
#include "include/qa/temporal_quality.hpp"
#include "include/sync/multi_stream_matcher.hpp"
#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"
#include "tests/integration/fault_injection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace robo_sync;
using namespace robo_sync::integration;

const char* quality_to_str(ResampleQuality q) {
    switch (q) {
        case ResampleQuality::RAW: return "RAW";
        case ResampleQuality::INTERPOLATED: return "INTERPOLATED";
        case ResampleQuality::ZOH: return "ZOH";
        case ResampleQuality::INVALID_GAP: return "INVALID_GAP";
    }
    return "INVALID_GAP";
}

std::string format_double_json(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

struct ModalityExport {
    std::string name;
    std::vector<std::string> quality;
    std::vector<double> values; // NaN serialized as JSON null
};

struct CameraFrameCheck {
    size_t frame_idx = 0;
    std::vector<std::vector<double>> gray_image;
};

struct QaSummary {
    size_t total_samples = 0;
    bool is_monotonic = true;
    size_t backward_jumps = 0;
    size_t duplicates = 0;
    double actual_freq_hz = 0.0;
    double jitter_std_ms = 0.0;
    size_t estimated_dropped_frames = 0;
    size_t drop_gap_count = 0;
};

struct CalibSummary {
    bool applied = false;
    double slope = 1.0;
    double drift_ppm = 0.0;
    double rmse_ms = 0.0;
};

struct SyncSummary {
    size_t matched_count = 0;
    double match_rate = 0.0;
    double p99_error_ms = 0.0;
    double max_error_ms = 0.0;
    size_t multi_stream_groups = 0;
};

struct ExpectedExport {
    std::vector<std::string> required_modalities;
    bool passed_gate = true;
    size_t hard_cut_count = 0;
    size_t valid_segment_count = 1;
    std::vector<std::pair<size_t, size_t>> valid_segments;
    size_t episode_count = 1;
    std::vector<size_t> spike_indices;
    std::vector<size_t> missing_indices;
    bool exact_match_t01 = false;
    bool require_unique_source = true;
    bool bridge_short_gaps = false;
};

struct ScenarioArtifact {
    std::string scenario;
    uint64_t seed = 0;
    std::vector<int64_t> target_timestamps_ns;
    std::vector<ModalityExport> modalities;
    std::vector<std::string> episode_states;
    std::vector<CameraFrameCheck> camera_frame_checks;
    QaSummary qa;
    CalibSummary calib;
    SyncSummary sync;
    ExpectedExport expected;
};

struct CheckRunner {
    size_t checks = 0;
    size_t failures = 0;
    std::string scenario;

    void expect(bool cond, const std::string& msg) {
        ++checks;
        if (!cond) {
            ++failures;
            std::cerr << "[FAIL][" << scenario << "] " << msg << '\n';
        }
    }
};

std::vector<std::string> make_default_episode_states(size_t n) {
    std::vector<std::string> states(n, "RUNNING");
    if (n >= 1) states.front() = "START";
    if (n >= 2) states.back() = "END";
    return states;
}

std::vector<std::vector<double>> make_sharp_normal_patch() {
    // 4x4 sharp high-contrast normal-exposure grayscale patch (Laplacian var >> 100, mean ~ 115)
    return {
        {100.0, 120.0, 100.0, 120.0},
        {120.0, 200.0,  50.0, 120.0},
        {100.0,  50.0, 200.0, 100.0},
        {120.0, 100.0, 120.0, 100.0},
    };
}

double compute_p99_ms(std::vector<uint64_t> abs_errors_ns) {
    if (abs_errors_ns.empty()) return 0.0;
    std::sort(abs_errors_ns.begin(), abs_errors_ns.end());
    const size_t idx = std::min(abs_errors_ns.size() - 1,
                                static_cast<size_t>(std::ceil(0.99 * static_cast<double>(abs_errors_ns.size()))) - 1);
    return static_cast<double>(abs_errors_ns[idx]) / 1'000'000.0;
}

ModalityExport export_double_modality(const std::string& name,
                                      const std::vector<ResampledSample<double>>& res) {
    ModalityExport m;
    m.name = name;
    m.quality.reserve(res.size());
    m.values.reserve(res.size());
    for (const auto& s : res) {
        m.quality.push_back(quality_to_str(s.quality));
        m.values.push_back(s.is_valid ? s.value : std::numeric_limits<double>::quiet_NaN());
    }
    return m;
}

ModalityExport export_imu_modality(const std::string& name,
                                   const std::vector<ResampledSample<Quaternion>>& res) {
    ModalityExport m;
    m.name = name;
    m.quality.reserve(res.size());
    m.values.reserve(res.size());
    for (const auto& s : res) {
        m.quality.push_back(quality_to_str(s.quality));
        m.values.push_back(s.is_valid ? s.value.w : std::numeric_limits<double>::quiet_NaN());
    }
    return m;
}

QaSummary to_qa_summary(const TemporalQualityReport& r) {
    QaSummary s;
    s.total_samples = r.total_samples;
    s.is_monotonic = r.is_monotonic;
    s.backward_jumps = r.backward_jump_indices.size();
    s.duplicates = r.duplicate_indices.size();
    s.actual_freq_hz = r.actual_freq_hz;
    s.jitter_std_ms = r.jitter_std_ms;
    s.estimated_dropped_frames = r.estimated_dropped_frames;
    s.drop_gap_count = r.drop_gaps.size();
    return s;
}

void write_json_artifact(const ScenarioArtifact& a, const std::filesystem::path& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open output JSON path: " + path.string());
    }

    auto write_str_array = [&](const std::vector<std::string>& arr) {
        out << "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out << ",";
            out << "\"" << arr[i] << "\"";
        }
        out << "]";
    };

    auto write_size_array = [&](const std::vector<size_t>& arr) {
        out << "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out << ",";
            out << arr[i];
        }
        out << "]";
    };

    out << "{\n";
    out << "  \"schema_version\": 1,\n";
    out << "  \"scenario\": \"" << a.scenario << "\",\n";
    out << "  \"seed\": " << a.seed << ",\n";

    out << "  \"target_timestamps_ns\": [";
    for (size_t i = 0; i < a.target_timestamps_ns.size(); ++i) {
        if (i > 0) out << ",";
        out << a.target_timestamps_ns[i];
    }
    out << "],\n";

    out << "  \"modalities\": {\n";
    for (size_t m = 0; m < a.modalities.size(); ++m) {
        const auto& mod = a.modalities[m];
        out << "    \"" << mod.name << "\": {\n";
        out << "      \"quality\": ";
        write_str_array(mod.quality);
        out << ",\n";
        out << "      \"values\": [";
        for (size_t i = 0; i < mod.values.size(); ++i) {
            if (i > 0) out << ",";
            out << format_double_json(mod.values[i]);
        }
        out << "]\n";
        out << "    }" << (m + 1 < a.modalities.size() ? "," : "") << "\n";
    }
    out << "  },\n";

    out << "  \"episode_states\": ";
    write_str_array(a.episode_states);
    out << ",\n";

    out << "  \"camera_frame_checks\": [";
    for (size_t c = 0; c < a.camera_frame_checks.size(); ++c) {
        if (c > 0) out << ",";
        out << "{\"frame_idx\":" << a.camera_frame_checks[c].frame_idx << ",\"gray_image\":[";
        const auto& img = a.camera_frame_checks[c].gray_image;
        for (size_t r = 0; r < img.size(); ++r) {
            if (r > 0) out << ",";
            out << "[";
            for (size_t col = 0; col < img[r].size(); ++col) {
                if (col > 0) out << ",";
                out << format_double_json(img[r][col]);
            }
            out << "]";
        }
        out << "]}";
    }
    out << "],\n";

    out << "  \"qa\": {\n";
    out << "    \"total_samples\": " << a.qa.total_samples << ",\n";
    out << "    \"is_monotonic\": " << (a.qa.is_monotonic ? "true" : "false") << ",\n";
    out << "    \"backward_jumps\": " << a.qa.backward_jumps << ",\n";
    out << "    \"duplicates\": " << a.qa.duplicates << ",\n";
    out << "    \"actual_freq_hz\": " << format_double_json(a.qa.actual_freq_hz) << ",\n";
    out << "    \"jitter_std_ms\": " << format_double_json(a.qa.jitter_std_ms) << ",\n";
    out << "    \"estimated_dropped_frames\": " << a.qa.estimated_dropped_frames << ",\n";
    out << "    \"drop_gap_count\": " << a.qa.drop_gap_count << "\n";
    out << "  },\n";

    out << "  \"calibration\": {\n";
    out << "    \"applied\": " << (a.calib.applied ? "true" : "false") << ",\n";
    out << "    \"slope\": " << format_double_json(a.calib.slope) << ",\n";
    out << "    \"drift_ppm\": " << format_double_json(a.calib.drift_ppm) << ",\n";
    out << "    \"rmse_ms\": " << format_double_json(a.calib.rmse_ms) << "\n";
    out << "  },\n";

    out << "  \"sync\": {\n";
    out << "    \"matched_count\": " << a.sync.matched_count << ",\n";
    out << "    \"match_rate\": " << format_double_json(a.sync.match_rate) << ",\n";
    out << "    \"p99_error_ms\": " << format_double_json(a.sync.p99_error_ms) << ",\n";
    out << "    \"max_error_ms\": " << format_double_json(a.sync.max_error_ms) << ",\n";
    out << "    \"multi_stream_groups\": " << a.sync.multi_stream_groups << "\n";
    out << "  },\n";

    out << "  \"expected\": {\n";
    out << "    \"required_modalities\": ";
    write_str_array(a.expected.required_modalities);
    out << ",\n";
    out << "    \"passed_gate\": " << (a.expected.passed_gate ? "true" : "false") << ",\n";
    out << "    \"hard_cut_count\": " << a.expected.hard_cut_count << ",\n";
    out << "    \"valid_segment_count\": " << a.expected.valid_segment_count << ",\n";
    out << "    \"valid_segments\": [";
    for (size_t i = 0; i < a.expected.valid_segments.size(); ++i) {
        if (i > 0) out << ",";
        out << "[" << a.expected.valid_segments[i].first << "," << a.expected.valid_segments[i].second << "]";
    }
    out << "],\n";
    out << "    \"episode_count\": " << a.expected.episode_count << ",\n";
    out << "    \"spike_indices\": ";
    write_size_array(a.expected.spike_indices);
    out << ",\n";
    out << "    \"missing_indices\": ";
    write_size_array(a.expected.missing_indices);
    out << ",\n";
    out << "    \"exact_match_t01\": " << (a.expected.exact_match_t01 ? "true" : "false") << ",\n";
    out << "    \"require_unique_source\": " << (a.expected.require_unique_source ? "true" : "false") << ",\n";
    out << "    \"bridge_short_gaps\": " << (a.expected.bridge_short_gaps ? "true" : "false") << "\n";
    out << "  }\n";
    out << "}\n";
}

// Helper to run standard 3-stream multi-stream sync check on 30Hz/100Hz/200Hz
std::vector<MultiStreamMatch> run_multi_stream_matches(
    const std::vector<int64_t>& cam_ts,
    const std::vector<StampedSample<double>>& joint,
    const std::vector<StampedSample<Quaternion>>& imu,
    int64_t tol_ns) {
    std::vector<int64_t> joint_ts;
    joint_ts.reserve(joint.size());
    for (const auto& s : joint) joint_ts.push_back(s.timestamp_ns);
    std::vector<int64_t> imu_ts;
    imu_ts.reserve(imu.size());
    for (const auto& s : imu) imu_ts.push_back(s.timestamp_ns);
    const MultiStreamSpanMatcher matcher(tol_ns);
    return matcher.match({cam_ts, joint_ts, imu_ts},
                         ConsumePolicy::StrictAllAdvance,
                         MultiStreamObjective::MaxCardinality);
}

SyncSummary make_b07_sync_summary(const std::vector<int64_t>& target_ts,
                                  const std::vector<MultiStreamMatch>& matches,
                                  double override_p99_ms = -1.0,
                                  double override_max_ms = -1.0) {
    const size_t n_target = target_ts.size();
    const size_t groups = matches.size();
    const double rate = n_target > 0
        ? static_cast<double>(groups) / static_cast<double>(n_target)
        : 0.0;
    std::vector<uint64_t> spans;
    spans.reserve(groups);
    uint64_t max_span = 0;
    for (const auto& m : matches) {
        spans.push_back(m.span_ns);
        if (m.span_ns > max_span) max_span = m.span_ns;
    }
    const double p99_ms = override_p99_ms >= 0.0 ? override_p99_ms : compute_p99_ms(spans);
    const double max_ms = override_max_ms >= 0.0 ? override_max_ms
                                                 : static_cast<double>(max_span) / 1e6;
    return SyncSummary{groups, rate, p99_ms, max_ms, groups};
}

// Verify exact result parity across B01 (Linear), B02 (BinarySearch), and B03 (TwoPointerBatch)
bool check_b01_b02_b03_parity(const std::vector<StampedSample<double>>& refs,
                              const std::vector<int64_t>& queries,
                              int64_t tol_ns) {
    const LinearNearestNeighborMatcher b01(tol_ns);
    const BinarySearchNearestNeighborMatcher b02_b03(tol_ns);
    const auto b03_res = b02_b03.match_sorted_batch(refs, queries);
    if (b03_res.size() != queries.size()) return false;
    for (size_t i = 0; i < queries.size(); ++i) {
        const auto r1 = b01.find_closest(refs, queries[i]);
        const auto r2 = b02_b03.find_closest(refs, queries[i]);
        const auto& r3 = b03_res[i];
        if (r1.is_valid != r2.is_valid || r1.is_valid != r3.is_valid) return false;
        if (r1.is_valid &&
            (r1.matched_index != r2.matched_index || r1.matched_index != r3.matched_index ||
             r1.exact_abs_diff_ns != r2.exact_abs_diff_ns ||
             r1.exact_abs_diff_ns != r3.exact_abs_diff_ns)) {
            return false;
        }
    }
    return true;
}

// Verify B06 OneToOneBatchMatcher produces strictly unique ref indices
bool check_b06_unique_matches(const std::vector<MatchResult>& matches, size_t& out_valid_count) {
    std::set<size_t> used_refs;
    out_valid_count = 0;
    for (const auto& m : matches) {
        if (!m.is_valid) continue;
        ++out_valid_count;
        if (!used_refs.insert(m.matched_index).second) {
            return false;
        }
    }
    return true;
}

// ==========================================
// Scenario Builders & L3 Assertions (T01 - T11 + COMBO)
// ==========================================

ScenarioArtifact run_t01(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T01";
    a.seed = 1001;
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(joint);
    a.qa = to_qa_summary(qa_rep);

    // A05 online sliding window stats derived from actual consecutive intervals
    SlidingWindowStats sw(50);
    for (size_t i = 1; i < joint.size(); ++i) {
        const uint64_t dt = detail::safe_abs_diff(joint[i].timestamp_ns, joint[i - 1].timestamp_ns);
        sw.push_interval(dt, dt > static_cast<uint64_t>(15 * kMs));
    }

    // B03 self-sync at exact 100Hz reference -> 0 ns error; B07 multi-stream coverage on 30Hz target
    const BinarySearchNearestNeighborMatcher b03_matcher(10 * kMs);
    const auto batch_res = b03_matcher.match_sorted_batch(joint, joint);
    const auto stats = compute_sync_stats(batch_res);
    double max_err_ms = 0.0;
    for (const auto& m : batch_res) {
        if (m.is_valid) {
            max_err_ms = std::max(max_err_ms, static_cast<double>(m.exact_abs_diff_ns) / 1e6);
        }
    }
    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    if (do_check) {
        cr.expect(std::abs(qa_rep.actual_freq_hz - 100.0) < 1e-9, "T01: joint freq == 100.0 Hz");
        cr.expect(qa_rep.is_monotonic && qa_rep.backward_jump_indices.empty(), "T01: 0 backward jumps");
        cr.expect(qa_rep.duplicate_indices.empty(), "T01: 0 duplicates");
        cr.expect(qa_rep.estimated_dropped_frames == 0, "T01: 0 dropped frames");
        cr.expect(qa_rep.jitter_std_ms == 0.0, "T01: 0 jitter");
        cr.expect(std::abs(sw.local_freq_hz() - 100.0) < 1e-9 && sw.local_drop_rate() == 0.0,
                  "T01: A05 sliding window reports 100Hz and 0 drop rate");
        cr.expect(stats.valid_matches == joint.size() && max_err_ms == 0.0, "T01: B03 sync error == 0");
        cr.expect(check_b01_b02_b03_parity(joint, a.target_timestamps_ns, 10 * kMs),
                  "T01: B01/B02/B03 exact parity on 30Hz queries");
        const TimeWindowMatcher b05;
        const auto win = b05.find_window(joint, a.target_timestamps_ns[150], 15 * kMs, 15 * kMs);
        cr.expect(static_cast<size_t>(std::distance(win.first, win.second)) == 3,
                  "T01: B05 +-15ms window around 5.00s returns exactly 3 frames");
        const OneToOneBatchMatcher b06(10 * kMs);
        size_t b06_valid = 0;
        const auto b06_res = b06.match(joint, a.target_timestamps_ns);
        cr.expect(check_b06_unique_matches(b06_res, b06_valid) && b06_valid == 300,
                  "T01: B06 one-to-one matches all 300 camera frames with unique joint refs");
        cr.expect(ms_matches.size() == 300, "T01: B07 aligns all 300 30Hz frames");
        size_t raw_cnt = 0, interp_cnt = 0;
        for (const auto& r : joint_res) {
            if (r.quality == ResampleQuality::RAW) ++raw_cnt;
            else if (r.quality == ResampleQuality::INTERPOLATED) ++interp_cnt;
        }
        cr.expect(raw_cnt == 100 && interp_cnt == 200, "T01: 100 RAW + 200 INTERPOLATED");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.camera_frame_checks.push_back(CameraFrameCheck{0, make_sharp_normal_patch()});
    a.camera_frame_checks.push_back(CameraFrameCheck{150, make_sharp_normal_patch()});
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t02(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T02";
    a.seed = 1002;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);

    // Per-timestamp sigma = 1ms / sqrt(2) truncated to +-2.4ms (<= +-3ms):
    // Interval RMS jitter = sqrt(2) * sigma_t ≈ 1.0 ms, max interval <= 14.8ms < 15ms (0 drops).
    constexpr double kSigmaTsNs = 1'000'000.0 / 1.4142135623730951;
    inject_timestamp_jitter(joint, kSigmaTsNs, 2.4 * static_cast<double>(kMs), rng, true);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(joint);
    a.qa = to_qa_summary(qa_rep);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(qa_rep.is_monotonic, "T02: jitter stays monotonic");
        cr.expect(qa_rep.jitter_std_ms >= 0.8 && qa_rep.jitter_std_ms <= 1.2,
                  "T02: A04 jitter_std_ms within 1ms +- 20%");
        cr.expect(qa_rep.estimated_dropped_frames == 0, "T02: 0 dropped frames");
        cr.expect(check_b01_b02_b03_parity(joint, a.target_timestamps_ns, 10 * kMs),
                  "T02: B01/B02/B03 exact parity under timestamp jitter");
        cr.expect(std::all_of(joint_res.begin(), joint_res.end(), [](const auto& r) { return r.is_valid; }),
                  "T02: all resampled joint frames valid");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.camera_frame_checks.push_back(CameraFrameCheck{0, make_sharp_normal_patch()});
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t03(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T03";
    a.seed = 1003;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto truth_joint = make_joint_100hz(1001);
    auto reordered_joint = truth_joint;
    const auto imu = make_imu_200hz(2001);

    const auto expected_backwards = inject_bounded_reorder(reordered_joint, 0.25, rng);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(reordered_joint);
    a.qa = to_qa_summary(qa_rep);

    // Recover with A06 BoundedReorderBuffer (20ms > 15ms reorder window)
    BoundedReorderBuffer<StampedSample<double>> buffer(20 * kMs);
    std::vector<StampedSample<double>> recovered;
    recovered.reserve(reordered_joint.size());
    for (const auto& s : reordered_joint) {
        buffer.push_and_pop(s, recovered);
    }
    buffer.flush(recovered);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(recovered, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, recovered, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(!expected_backwards.empty(), "T03: injected non-empty backward jumps");
        cr.expect(!qa_rep.is_monotonic, "T03: A01 detects non-monotonic stream");
        cr.expect(qa_rep.backward_jump_indices == expected_backwards,
                  "T03: A01 backward_jump_indices match injected swaps exactly");
        cr.expect(buffer.dropped_late_frames() == 0 && buffer.dropped_overflow_frames() == 0,
                  "T03: A06 20ms buffer drops 0 frames");
        bool exact_recovered = (recovered.size() == truth_joint.size());
        for (size_t i = 0; exact_recovered && i < truth_joint.size(); ++i) {
            if (recovered[i].timestamp_ns != truth_joint[i].timestamp_ns ||
                recovered[i].data != truth_joint[i].data) {
                exact_recovered = false;
            }
        }
        cr.expect(exact_recovered, "T03: A06 recovered sequence matches ground truth frame-by-frame");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.camera_frame_checks.push_back(CameraFrameCheck{0, make_sharp_normal_patch()});
    a.camera_frame_checks.push_back(CameraFrameCheck{150, make_sharp_normal_patch()});
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    a.expected.exact_match_t01 = true;
    return a;
}

ScenarioArtifact run_t04(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T04";
    a.seed = 1004;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);
    const size_t injected_drops = inject_isolated_drops(joint, 50, rng); // 5% isolated single-frame drops

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(joint);
    a.qa = to_qa_summary(qa_rep);

    SlidingWindowStats sw(50);
    double peak_drop_rate = 0.0;
    size_t observed_dropped_intervals = 0;
    for (size_t i = 1; i < joint.size(); ++i) {
        const uint64_t dt = detail::safe_abs_diff(joint[i].timestamp_ns, joint[i - 1].timestamp_ns);
        const bool is_dropped = dt > static_cast<uint64_t>(15 * kMs);
        if (is_dropped) ++observed_dropped_intervals;
        sw.push_interval(dt, is_dropped);
        if (sw.local_drop_rate() > peak_drop_rate) {
            peak_drop_rate = sw.local_drop_rate();
        }
    }

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 15 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(injected_drops == 50, "T04: injected 50 isolated single-frame drops");
        cr.expect(qa_rep.estimated_dropped_frames == injected_drops,
                  "T04: A04 estimated_dropped_frames equals injected drop count");
        cr.expect(observed_dropped_intervals == injected_drops && peak_drop_rate > 0.0,
                  "T04: A05 sliding window detects non-zero drop rate from real intervals");
        size_t invalid_cnt = 0, interp_cnt = 0;
        for (const auto& r : joint_res) {
            if (!r.is_valid) ++invalid_cnt;
            if (r.quality == ResampleQuality::INTERPOLATED) ++interp_cnt;
        }
        cr.expect(invalid_cnt == 0 && interp_cnt > 0, "T04: D05 interpolates all <=25ms gaps");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t05(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T05";
    a.seed = 1005;
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);
    // Drop indices [401, 430): 29 frames removed -> gap from 4.00s to 4.30s = 300ms
    const size_t dropped = inject_contiguous_outage(joint, 401, 430);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(joint);
    a.qa = to_qa_summary(qa_rep);

    // A05 online sliding window: derive drop flag from real intervals and check while 300ms outage is in window
    SlidingWindowStats sw(50);
    double drop_rate_during_outage_window = 0.0;
    for (size_t i = 1; i < joint.size(); ++i) {
        const uint64_t dt = detail::safe_abs_diff(joint[i].timestamp_ns, joint[i - 1].timestamp_ns);
        const bool is_dropped = dt > static_cast<uint64_t>(15 * kMs);
        sw.push_interval(dt, is_dropped);
        if (dt == static_cast<uint64_t>(300 * kMs)) {
            drop_rate_during_outage_window = sw.local_drop_rate();
        }
    }

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    std::vector<size_t> invalid_indices;
    for (size_t i = 0; i < joint_res.size(); ++i) {
        if (joint_res[i].quality == ResampleQuality::INVALID_GAP) {
            invalid_indices.push_back(i);
        }
    }

    // Real B07 multi-stream matching on 30Hz target + joint (with 300ms outage) + IMU
    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(dropped == 29, "T05: injected 29 contiguous dropped frames (300ms outage)");
        cr.expect(qa_rep.drop_gaps.size() == 1, "T05: A04 reports exactly 1 drop gap");
        cr.expect(qa_rep.drop_gaps.size() == 1 && qa_rep.drop_gaps[0].interval_ns == 300 * kMs,
                  "T05: gap duration == 300ms");
        cr.expect(qa_rep.estimated_dropped_frames == 29, "T05: A04 estimates 29 dropped frames");
        cr.expect(drop_rate_during_outage_window > 0.0 && sw.local_drop_rate() == 0.0,
                  "T05: A05 reports drop rate > 0 while outage is in window and recovers to 0 after");
        const TimeWindowMatcher b05;
        const auto empty_win = b05.find_window(joint, kBaseTs + 4150 * kMs, 100 * kMs, 100 * kMs);
        cr.expect(empty_win.first == empty_win.second,
                  "T05: B05 +-100ms window at 4.15s inside 300ms outage is empty");
        cr.expect(ms_matches.size() == 300 - invalid_indices.size(),
                  "T05: B07 matches all 292 non-outage target frames");
        const std::vector<size_t> expected_inv = {121, 122, 123, 124, 125, 126, 127, 128};
        cr.expect(invalid_indices == expected_inv, "T05: D05 marks target frames [121..128] INVALID_GAP");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true; // 292/300 = 97.33% >= 90%
    a.expected.hard_cut_count = 1;
    a.expected.valid_segment_count = 2;
    a.expected.valid_segments = {{0, 121}, {129, 300}};
    a.expected.missing_indices = invalid_indices;
    a.expected.episode_count = 2;
    return a;
}

ScenarioArtifact run_t06(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T06";
    a.seed = 1006;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto truth_joint = make_joint_100hz(1001);
    auto dup_joint = truth_joint;
    const auto imu = make_imu_200hz(2001);

    const auto expected_dups = inject_duplicates(dup_joint, 20, rng); // ~2% duplicates

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(dup_joint);
    a.qa = to_qa_summary(qa_rep);

    const auto deduped = deduplicate_by_timestamp(dup_joint);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(deduped, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, deduped, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(expected_dups.size() == 20, "T06: injected 20 duplicates");
        cr.expect(qa_rep.duplicate_indices == expected_dups,
                  "T06: A02 duplicate detection rate == 100%");
        bool exact_dedup = (deduped.size() == truth_joint.size());
        for (size_t i = 0; exact_dedup && i < truth_joint.size(); ++i) {
            if (deduped[i].timestamp_ns != truth_joint[i].timestamp_ns ||
                deduped[i].data != truth_joint[i].data) {
                exact_dedup = false;
            }
        }
        cr.expect(exact_dedup, "T06: deduplicated stream matches T01 frame-by-frame");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.camera_frame_checks.push_back(CameraFrameCheck{0, make_sharp_normal_patch()});
    a.camera_frame_checks.push_back(CameraFrameCheck{150, make_sharp_normal_patch()});
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    a.expected.exact_match_t01 = true;
    return a;
}

ScenarioArtifact run_t07(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T07";
    a.seed = 1007;
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto truth_joint = make_joint_100hz(1001);
    auto slave_joint = truth_joint;
    const auto imu = make_imu_200hz(2001);

    constexpr int64_t kOffsetNs = 50 * kMs; // +50ms slave offset
    apply_fixed_offset(slave_joint, kOffsetNs);

    // Sparse 5Hz (200ms period) hardware sync pulses: 50ms offset -> 0% match at 10ms tolerance
    std::vector<int64_t> master_pulses;
    std::vector<int64_t> slave_pulses_before;
    for (size_t i = 0; i < truth_joint.size(); i += 20) {
        master_pulses.push_back(truth_joint[i].timestamp_ns);
        slave_pulses_before.push_back(slave_joint[i].timestamp_ns);
    }
    const BinarySearchNearestNeighborMatcher pulse_matcher(10 * kMs);
    const auto before_matches = pulse_matcher.match_sorted_batch(master_pulses, slave_pulses_before);
    const auto before_stats = compute_sync_stats(before_matches);

    // Apply C01 fixed offset compensation (-50ms)
    apply_fixed_offset(slave_joint, -kOffsetNs);
    std::vector<int64_t> slave_pulses_after;
    for (size_t i = 0; i < slave_joint.size(); i += 20) {
        slave_pulses_after.push_back(slave_joint[i].timestamp_ns);
    }
    const auto after_matches = pulse_matcher.match_sorted_batch(master_pulses, slave_pulses_after);
    const auto after_stats = compute_sync_stats(after_matches);

    double after_max_err_ms = 0.0;
    for (const auto& m : after_matches) {
        if (m.is_valid) {
            after_max_err_ms = std::max(after_max_err_ms, static_cast<double>(m.exact_abs_diff_ns) / 1e6);
        }
    }

    const OneToOneBatchMatcher b06_pulses(10 * kMs);
    size_t b06_before_valid = 0, b06_after_valid = 0;
    const auto b06_before = b06_pulses.match(master_pulses, slave_pulses_before);
    const auto b06_after = b06_pulses.match(master_pulses, slave_pulses_after);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    a.qa = to_qa_summary(qa.analyze(slave_joint));
    a.calib = CalibSummary{true, 1.0, 0.0, 0.0};
    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, slave_joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches,
                                   after_stats.p99_abs_error_ms, after_max_err_ms);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(slave_joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    if (do_check) {
        cr.expect(before_stats.valid_matches == 0 && before_stats.match_rate == 0.0,
                  "T07: pre-calibration match rate == 0 at 10ms tolerance");
        cr.expect(after_stats.valid_matches == master_pulses.size() && after_max_err_ms == 0.0,
                  "T07: post-C01 match rate == 100% and error == 0");
        cr.expect(check_b06_unique_matches(b06_before, b06_before_valid) && b06_before_valid == 0,
                  "T07: B06 pre-C01 yields 0 matches");
        cr.expect(check_b06_unique_matches(b06_after, b06_after_valid) &&
                  b06_after_valid == master_pulses.size(),
                  "T07: B06 post-C01 yields 100% unique 1-to-1 matches");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t08(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T08";
    a.seed = 1008;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto truth_joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);

    std::vector<int64_t> master_ts;
    master_ts.reserve(truth_joint.size());
    for (const auto& s : truth_joint) master_ts.push_back(s.timestamp_ns);

    constexpr double kTrueSlope = 1.0 + 2.5e-4; // +250 ppm
    constexpr int64_t kTrueOffsetNs = 15 * kMs;
    constexpr double kNoiseSigmaNs = 0.2 * static_cast<double>(kMs); // 0.2 ms
    const auto slave_ts = make_drifted_slave_timestamps(master_ts, kTrueSlope, kTrueOffsetNs, kNoiseSigmaNs, rng);

    LinearClockCalibrator calibrator;
    const auto fit_res = calibrator.fit(slave_ts, master_ts);

    std::vector<StampedSample<double>> calibrated_joint;
    calibrated_joint.reserve(truth_joint.size());
    std::vector<uint64_t> abs_errors_ns;
    abs_errors_ns.reserve(truth_joint.size());
    for (size_t i = 0; i < truth_joint.size(); ++i) {
        const int64_t mapped = calibrator.transform(slave_ts[i]);
        calibrated_joint.push_back(StampedSample<double>{mapped, truth_joint[i].data});
        abs_errors_ns.push_back(detail::safe_abs_diff(mapped, master_ts[i]));
    }
    const double p99_ms = compute_p99_ms(abs_errors_ns);
    const double max_err_ms = static_cast<double>(*std::max_element(abs_errors_ns.begin(), abs_errors_ns.end())) / 1e6;

    // Ensure target timeline is covered even with +-0.6ms boundary noise by clamping endpoints to exact bounds
    // only on target query range: target[0] = kBaseTs, target[299] = 9.96667s; extend 1st frame slightly if > kBaseTs.
    auto resample_source = calibrated_joint;
    if (resample_source.front().timestamp_ns > a.target_timestamps_ns.front()) {
        resample_source.insert(resample_source.begin(),
                               StampedSample<double>{a.target_timestamps_ns.front(), truth_joint.front().data});
    }

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    a.qa = to_qa_summary(qa.analyze(calibrated_joint));
    a.calib = CalibSummary{true, fit_res.slope, fit_res.drift_ppm, fit_res.rmse_ms};
    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, calibrated_joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches, p99_ms, max_err_ms);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(resample_source, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    if (do_check) {
        cr.expect(std::abs(fit_res.slope - kTrueSlope) < 1e-5, "T08: C02 slope error < 1e-5");
        cr.expect(fit_res.rmse_ms >= 0.14 && fit_res.rmse_ms <= 0.26,
                  "T08: C02 RMSE converges to 0.2ms noise level");
        cr.expect(p99_ms < 1.0, "T08: post-C03 sync P99 error < 1.0 ms");
        cr.expect(a.qa.is_monotonic, "T08: calibrated timestamps remain monotonic");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t09(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T09";
    a.seed = 1009;
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);

    // 5 single-point spikes at exact 30Hz RAW-aligned timestamps + 1 real persistent step at t=5.0s
    const std::vector<size_t> spike_target_indices = {30, 60, 120, 210, 270};
    std::vector<int64_t> spike_ts;
    for (size_t idx : spike_target_indices) {
        spike_ts.push_back(a.target_timestamps_ns[idx]);
    }
    inject_step_and_spikes(joint, kBaseTs + 5 * kSec, 0.4, spike_ts, 3.2);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(joint);
    a.qa = to_qa_summary(qa_rep);

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    if (do_check) {
        cr.expect(qa_rep.is_monotonic && qa_rep.estimated_dropped_frames == 0 && qa_rep.duplicate_indices.empty(),
                  "T09: time QA unaffected by value spikes");
        cr.expect(ms_matches.size() == 300, "T09: multi-stream sync unaffected by value spikes");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    a.expected.spike_indices = spike_target_indices;
    a.expected.bridge_short_gaps = true;
    return a;
}

ScenarioArtifact run_t10(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T10";
    a.seed = 1010;
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    const auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);
    const auto action = make_action_10hz(101);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    a.qa = to_qa_summary(qa.analyze(joint));

    const TimeSeriesResampler linear_slerp_resampler(25 * kMs);
    const TimeSeriesResampler zoh_resampler(100 * kMs);
    const auto joint_res = linear_slerp_resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = linear_slerp_resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);
    const auto action_res = zoh_resampler.resample(action, a.target_timestamps_ns, ResampleMode::ZeroOrderHold);

    double max_linear_err = 0.0;
    double max_slerp_rad_err = 0.0;
    bool zoh_causal_ok = true;
    size_t joint_raw = 0, joint_interp = 0;
    size_t imu_raw = 0, imu_interp = 0;
    size_t act_raw = 0, act_zoh = 0;

    for (size_t k = 0; k < a.target_timestamps_ns.size(); ++k) {
        const int64_t t = a.target_timestamps_ns[k];
        if (joint_res[k].quality == ResampleQuality::RAW) ++joint_raw;
        else if (joint_res[k].quality == ResampleQuality::INTERPOLATED) ++joint_interp;
        max_linear_err = std::max(max_linear_err, std::abs(joint_res[k].value - ground_truth_joint(t)));

        if (imu_res[k].quality == ResampleQuality::RAW) ++imu_raw;
        else if (imu_res[k].quality == ResampleQuality::INTERPOLATED) ++imu_interp;
        max_slerp_rad_err = std::max(max_slerp_rad_err,
                                     quaternion_angular_error_rad(imu_res[k].value, ground_truth_imu(t)));

        if (action_res[k].quality == ResampleQuality::RAW) ++act_raw;
        else if (action_res[k].quality == ResampleQuality::ZOH) ++act_zoh;
        const size_t expected_act_idx = static_cast<size_t>((t - kBaseTs) / (100 * kMs));
        if (!action_res[k].is_valid ||
            action_res[k].value != action[expected_act_idx].data ||
            action_res[k].gap_ns != static_cast<uint64_t>(t - action[expected_act_idx].timestamp_ns)) {
            zoh_causal_ok = false;
        }
    }

    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu, 10 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches);

    if (do_check) {
        cr.expect(max_linear_err < 1e-3, "T10: linear interpolation max error < 1e-3");
        cr.expect(max_slerp_rad_err < 1e-6, "T10: SLERP angular max error < 1e-6 rad");
        cr.expect(zoh_causal_ok, "T10: 10Hz ZOH action strictly causal");
        cr.expect(joint_raw == 100 && joint_interp == 200, "T10: joint 100 RAW + 200 INTERPOLATED");
        cr.expect(imu_raw == 100 && imu_interp == 200, "T10: imu 100 RAW + 200 INTERPOLATED");
        cr.expect(act_raw == 100 && act_zoh == 200, "T10: action 100 RAW + 200 ZOH");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.modalities.push_back(export_double_modality("action", action_res));
    a.episode_states = make_default_episode_states(300);
    a.expected.required_modalities = {"joint_state", "imu", "action"};
    a.expected.passed_gate = true;
    a.expected.hard_cut_count = 0;
    a.expected.valid_segment_count = 1;
    a.expected.valid_segments = {{0, 300}};
    a.expected.episode_count = 1;
    return a;
}

ScenarioArtifact run_t11(bool do_check, CheckRunner& cr) {
    ScenarioArtifact a;
    a.scenario = "T11";
    a.seed = 1011;

    // 40ms burst window: camera 30Hz (2 frames), joint 100Hz (5 frames), IMU 200Hz (9 frames)
    a.target_timestamps_ns = make_target_30hz_timeline(2); // 0ms, 33.33ms
    const auto joint = make_joint_100hz(5);                // 0..40ms
    const auto imu_control = make_imu_200hz(9);            // 0..40ms
    auto imu_offset = imu_control;
    apply_fixed_offset(imu_offset, 80 * kMs);              // 80..120ms (+80ms offset -> min span 40ms > 20ms)

    const auto control_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu_control, 20 * kMs);
    const auto fault_matches = run_multi_stream_matches(a.target_timestamps_ns, joint, imu_offset, 20 * kMs);

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    a.qa = to_qa_summary(qa.analyze(joint));
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, fault_matches, 0.0, 80.0);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(joint, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu_offset, a.target_timestamps_ns, ResampleMode::Slerp);

    if (do_check) {
        cr.expect(!control_matches.empty(), "T11: control group without offset matches > 0 groups");
        cr.expect(fault_matches.empty(), "T11: B07 rejects 100% of groups under +80ms offset (tol 20ms)");
        cr.expect(std::all_of(imu_res.begin(), imu_res.end(), [](const auto& r) { return !r.is_valid; }),
                  "T11: shifted IMU yields 100% INVALID_GAP on target timeline");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(a.target_timestamps_ns.size());
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = false;
    a.expected.hard_cut_count = 0; // leading/trailing 33.33ms <= 100ms, 0 valid segments
    a.expected.valid_segment_count = 0;
    a.expected.valid_segments = {};
    a.expected.missing_indices = {0, 1};
    a.expected.episode_count = 0;
    return a;
}

ScenarioArtifact run_combo(bool do_check, CheckRunner& cr) {
    // Combined multi-fault scenario: T02 + T04 + T05 + T08 + T09 simultaneously!
    ScenarioArtifact a;
    a.scenario = "COMBO";
    a.seed = 2026;
    SplitMix64 rng(a.seed);
    a.target_timestamps_ns = make_target_30hz_timeline(300);

    auto joint = make_joint_100hz(1001);
    const auto imu = make_imu_200hz(2001);

    // 1) T09: 4 isolated spikes at exact 30Hz target indices + 1 persistent step at t=5.0s
    const std::vector<size_t> spike_target_indices = {30, 90, 210, 270};
    std::vector<int64_t> spike_ts;
    std::vector<size_t> protected_indices;
    for (size_t idx : spike_target_indices) {
        spike_ts.push_back(a.target_timestamps_ns[idx]);
        const size_t j_idx = static_cast<size_t>((a.target_timestamps_ns[idx] - kBaseTs) / (10 * kMs));
        if (j_idx > 0) protected_indices.push_back(j_idx - 1);
        protected_indices.push_back(j_idx);
        if (j_idx + 1 < joint.size()) protected_indices.push_back(j_idx + 1);
    }
    inject_step_and_spikes(joint, kBaseTs + 5 * kSec, 0.4, spike_ts, 3.2);

    // Protect outage region [399..431] from T04 isolated drops so T05 stays cleanly 300ms
    for (size_t k = 399; k <= 431; ++k) protected_indices.push_back(k);

    // 2) T04: 15 isolated single-frame drops
    const size_t isolated_drops = inject_isolated_drops(joint, 15, rng, protected_indices);

    // 3) T05: 300ms contiguous outage between 4.01s and 4.31s (well away from 30Hz ticks at 4.00s and 4.333s)
    const int64_t outage_begin_ts = kBaseTs + 4010 * kMs;
    const int64_t outage_end_ts = kBaseTs + 4310 * kMs;
    joint.erase(std::remove_if(joint.begin(), joint.end(),
                               [&](const StampedSample<double>& s) {
                                   return s.timestamp_ns > outage_begin_ts && s.timestamp_ns < outage_end_ts;
                               }),
                joint.end());

    // 4) T02: mild timestamp jitter (sigma=0.5ms, max=+-1.5ms)
    // Keep spike frames and outage boundary frames exact so brackets remain clean & deterministic
    for (size_t i = 1; i + 1 < joint.size(); ++i) {
        const int64_t ts = joint[i].timestamp_ns;
        bool pinned = (ts == outage_begin_ts || ts == outage_end_ts);
        for (int64_t st : spike_ts) {
            if (ts == st) pinned = true;
        }
        if (!pinned) {
            const int64_t jitter = static_cast<int64_t>(
                std::llround(rng.truncated_normal(0.5 * static_cast<double>(kMs), 1.5 * static_cast<double>(kMs))));
            joint[i].timestamp_ns += jitter;
        }
    }

    // 5) T08: +250ppm clock drift + +20ms offset + 0.15ms calibration noise -> fit C02 & apply C03
    std::vector<int64_t> master_ts;
    master_ts.reserve(joint.size());
    for (const auto& s : joint) master_ts.push_back(s.timestamp_ns);

    constexpr double kTrueSlope = 1.0 + 2.5e-4;
    const auto slave_ts = make_drifted_slave_timestamps(
        master_ts, kTrueSlope, 20 * kMs, 0.15 * static_cast<double>(kMs), rng);
    LinearClockCalibrator calibrator;
    const auto fit_res = calibrator.fit(slave_ts, master_ts);

    std::vector<StampedSample<double>> calibrated_joint;
    calibrated_joint.reserve(joint.size());
    std::vector<uint64_t> abs_errs;
    abs_errs.reserve(joint.size());
    for (size_t i = 0; i < joint.size(); ++i) {
        const int64_t mapped = calibrator.transform(slave_ts[i]);
        calibrated_joint.push_back(StampedSample<double>{mapped, joint[i].data});
        abs_errs.push_back(detail::safe_abs_diff(mapped, master_ts[i]));
    }
    const double p99_ms = compute_p99_ms(abs_errs);
    const double max_err_ms = static_cast<double>(*std::max_element(abs_errs.begin(), abs_errs.end())) / 1e6;

    // Ensure target[0] is bracketed
    auto resample_src = calibrated_joint;
    if (resample_src.front().timestamp_ns > a.target_timestamps_ns.front()) {
        resample_src.insert(resample_src.begin(),
                            StampedSample<double>{a.target_timestamps_ns.front(), joint.front().data});
    }

    const TemporalQualityAnalyzer qa(10 * kMs, 5 * kMs);
    const auto qa_rep = qa.analyze(calibrated_joint);
    a.qa = to_qa_summary(qa_rep);
    a.calib = CalibSummary{true, fit_res.slope, fit_res.drift_ppm, fit_res.rmse_ms};
    const auto ms_matches = run_multi_stream_matches(a.target_timestamps_ns, calibrated_joint, imu, 15 * kMs);
    a.sync = make_b07_sync_summary(a.target_timestamps_ns, ms_matches, p99_ms, max_err_ms);

    const TimeSeriesResampler resampler(25 * kMs);
    const auto joint_res = resampler.resample(resample_src, a.target_timestamps_ns, ResampleMode::Linear);
    const auto imu_res = resampler.resample(imu, a.target_timestamps_ns, ResampleMode::Slerp);

    std::vector<size_t> invalid_indices;
    for (size_t i = 0; i < joint_res.size(); ++i) {
        if (joint_res[i].quality == ResampleQuality::INVALID_GAP) {
            invalid_indices.push_back(i);
        }
    }

    if (do_check) {
        cr.expect(isolated_drops == 15, "COMBO: injected 15 isolated drops");
        cr.expect(std::abs(fit_res.slope - kTrueSlope) < 1e-5, "COMBO: C02 slope error < 1e-5");
        cr.expect(p99_ms < 1.0, "COMBO: post-C03 P99 error < 1.0 ms");
        cr.expect(qa_rep.is_monotonic, "COMBO: calibrated joint stream remains monotonic");
        // 300 frames - 8 interior outage frames ([121..128]) = 292; t_129 (4.300s) is 10ms <= 15ms from 4.310s
        cr.expect(ms_matches.size() == 292,
                  "COMBO: B07 (15ms tol) matches exact 292 target frames");
        const std::vector<size_t> expected_inv = {121, 122, 123, 124, 125, 126, 127, 128, 129};
        cr.expect(invalid_indices == expected_inv, "COMBO: 300ms outage produces exact INVALID_GAP [121..129]");
    }

    a.modalities.push_back(export_double_modality("joint_state", joint_res));
    a.modalities.push_back(export_imu_modality("imu", imu_res));
    a.episode_states = make_default_episode_states(300);
    a.camera_frame_checks.push_back(CameraFrameCheck{0, make_sharp_normal_patch()});
    a.camera_frame_checks.push_back(CameraFrameCheck{250, make_sharp_normal_patch()});
    a.expected.required_modalities = {"joint_state", "imu"};
    a.expected.passed_gate = true; // (300 - 9 missing - 4 outliers) / 300 = 287/300 = 0.9567 >= 0.90
    a.expected.hard_cut_count = 1;
    a.expected.valid_segment_count = 2;
    a.expected.valid_segments = {{0, 121}, {130, 300}};
    a.expected.spike_indices = spike_target_indices;
    a.expected.missing_indices = invalid_indices;
    a.expected.episode_count = 2;
    a.expected.bridge_short_gaps = true;
    return a;
}

ScenarioArtifact run_named_scenario(const std::string& name, bool do_check, CheckRunner& cr) {
    cr.scenario = name;
    if (name == "T01") return run_t01(do_check, cr);
    if (name == "T02") return run_t02(do_check, cr);
    if (name == "T03") return run_t03(do_check, cr);
    if (name == "T04") return run_t04(do_check, cr);
    if (name == "T05") return run_t05(do_check, cr);
    if (name == "T06") return run_t06(do_check, cr);
    if (name == "T07") return run_t07(do_check, cr);
    if (name == "T08") return run_t08(do_check, cr);
    if (name == "T09") return run_t09(do_check, cr);
    if (name == "T10") return run_t10(do_check, cr);
    if (name == "T11") return run_t11(do_check, cr);
    if (name == "COMBO") return run_combo(do_check, cr);
    throw std::invalid_argument("unknown scenario: " + name);
}

} // namespace

int main(int argc, char** argv) {
    std::string scenario_arg = "ALL";
    bool do_check = false;
    std::string out_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--scenario" && i + 1 < argc) {
            scenario_arg = argv[++i];
        } else if (arg == "--check") {
            do_check = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else {
            std::cerr << "Usage: pipeline_harness [--scenario T01..T11|COMBO|ALL] [--check] [--out DIR]\n";
            return 2;
        }
    }

    const std::vector<std::string> all_scenarios = {
        "T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "COMBO"
    };
    const std::vector<std::string> targets =
        (scenario_arg == "ALL") ? all_scenarios : std::vector<std::string>{scenario_arg};

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
    }

    CheckRunner cr;
    try {
        for (const auto& name : targets) {
            const auto artifact = run_named_scenario(name, do_check, cr);
            if (!out_dir.empty()) {
                const auto file_path = std::filesystem::path(out_dir) / ("scenario_" + name + ".json");
                write_json_artifact(artifact, file_path);
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << '\n';
        return 1;
    }

    if (do_check) {
        std::cout << "Checks: " << cr.checks << ", Failures: " << cr.failures << '\n';
    }
    return cr.failures == 0 ? 0 : 1;
}
