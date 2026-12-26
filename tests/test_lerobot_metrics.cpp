#include "include/adapters/lerobot_metrics.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace robo_sync;
using namespace robo_sync::adapters;

size_t checks = 0;
size_t failures = 0;

void expect(bool cond, const std::string& msg) {
    ++checks;
    if (!cond) {
        ++failures;
        std::cerr << "[FAIL] " << msg << '\n';
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const std::string& msg) {
    ++checks;
    try {
        fn();
        ++failures;
        std::cerr << "[FAIL] expected exception: " << msg << '\n';
    } catch (const std::exception&) {
    }
}

void test_clean_episode_and_drop_gap_zoh() {
    constexpr int64_t kMs = 1'000'000LL;
    LeRobotEpisodeInput ep;
    ep.episode_index = 0;
    ep.fps = 20.0; // nominal 50ms, default max_gap = 75ms
    for (int i = 0; i < 10; ++i) {
        ep.timestamps_ns.push_back(i * 50 * kMs);
        ep.states.push_back({static_cast<double>(i), 0.5 * i});
        ep.actions.push_back({static_cast<double>(i) * 10.0});
    }
    const auto m = evaluate_lerobot_episode(ep);
    expect(m.is_monotonic && m.backward_jumps == 0 && m.estimated_dropped_frames == 0,
           "clean 20Hz episode has zero jumps and zero drops");
    expect(m.target_grid_frames == 10 && m.state_valid_ratio == 1.0 && m.action_valid_ratio == 1.0,
           "clean 20Hz episode has 100% state & action resample validity");
    expect(m.zoh_causality_verified, "clean episode passes strict ZOH causality check");

    // Inject a 150ms outage between frame 4 (200ms) and frame 5 (350ms): max_gap=75ms
    LeRobotEpisodeInput gapped;
    gapped.episode_index = 1;
    gapped.fps = 20.0;
    gapped.max_gap_ns = 75 * kMs;
    const std::vector<int64_t> ts = {0, 50 * kMs, 100 * kMs, 150 * kMs, 200 * kMs, 350 * kMs, 400 * kMs};
    for (size_t i = 0; i < ts.size(); ++i) {
        gapped.timestamps_ns.push_back(ts[i]);
        gapped.states.push_back({static_cast<double>(i)});
        gapped.actions.push_back({static_cast<double>(i) * 100.0});
    }
    const auto mg = evaluate_lerobot_episode(gapped);
    expect(mg.estimated_dropped_frames == 2, "150ms gap at 20Hz estimates 2 dropped frames");
    expect(mg.peak_sliding_drop_rate > 0.0, "A05 sliding window detects drop burst");
    // Target grid at 250ms (gap 50ms <= 75ms -> ZOH valid), 300ms (gap 100ms > 75ms -> ZOH INVALID_GAP!)
    expect(mg.action_zoh_count == 1 && mg.action_invalid_gap_count == 1,
           "D02 ZOH holds within 75ms and rejects stale hold at 100ms");
    expect(mg.state_invalid_gap_count == 2,
           "D01 linear rejects both 250ms and 300ms inside 150ms > 75ms gap");
    expect(mg.zoh_causality_verified, "gapped episode preserves strict ZOH causality");
}

void test_zoh_strict_causality_boundaries_and_isolation() {
    constexpr int64_t kMs = 1'000'000LL;
    const TimeSeriesResampler resampler(50 * kMs);

    // 1. Pre-first-frame MUST be INVALID_GAP (never selects future action!),
    //    duplicate timestamps deterministically select latest sample j = max{i : t_i <= t},
    //    outage > max_gap_ns MUST be INVALID_GAP, NaN action MUST be INVALID_GAP.
    const std::vector<StampedSample<std::vector<double>>> src = {
        {100 * kMs, {1.0}},
        {100 * kMs, {2.0}}, // duplicate timestamp -> latest value 2.0 must win
        {140 * kMs, {3.0}},
        {250 * kMs, {std::numeric_limits<double>::quiet_NaN()}},
        {300 * kMs, {5.0}},
    };
    const std::vector<int64_t> targets = {
        99 * kMs,  // before first sample -> INVALID_GAP (no future leakage!)
        100 * kMs, // exact duplicate -> RAW, value 2.0
        139 * kMs, // strictly before 140ms -> ZOH value 2.0 (NOT future 3.0!)
        191 * kMs, // 51ms after 140ms (> 50ms max_gap) -> INVALID_GAP
        260 * kMs, // 10ms after NaN at 250ms -> INVALID_GAP
        300 * kMs, // exact hit -> RAW, value 5.0
    };
    const auto out = resampler.resample(src, targets, ResampleMode::ZeroOrderHold);
    expect(verify_zoh_causality(src, targets, out, 50 * kMs), "verify_zoh_causality passes");
    expect(!out[0].is_valid && out[0].quality == ResampleQuality::INVALID_GAP,
           "pre-first-frame is INVALID_GAP (no future action leakage)");
    expect(out[1].is_valid && out[1].quality == ResampleQuality::RAW && out[1].value[0] == 2.0,
           "duplicate timestamp deterministically selects latest sample");
    expect(out[2].is_valid && out[2].quality == ResampleQuality::ZOH && out[2].value[0] == 2.0,
           "t=139ms strictly holds 100ms action (2.0), never peeking at 140ms (3.0)");
    expect(!out[3].is_valid && out[3].quality == ResampleQuality::INVALID_GAP,
           "gap > max_gap_ns refuses stale hold");
    expect(!out[4].is_valid && out[4].quality == ResampleQuality::INVALID_GAP,
           "NaN source action produces INVALID_GAP");
    expect(out[5].is_valid && out[5].value[0] == 5.0, "post-NaN valid action recovers cleanly");

    // 2. Cross-episode isolation: Episode 0 ends with action 999.0 at t=1000ms;
    //    Episode 1 starts with NaN at t=0ms — Episode 0's action must NEVER leak into Episode 1.
    LeRobotEpisodeInput ep0;
    ep0.episode_index = 0;
    ep0.fps = 10.0;
    ep0.timestamps_ns = {900 * kMs, 1000 * kMs};
    ep0.actions = {{999.0}, {999.0}};

    LeRobotEpisodeInput ep1;
    ep1.episode_index = 1;
    ep1.fps = 10.0;
    ep1.timestamps_ns = {0, 100 * kMs};
    ep1.actions = {{std::numeric_limits<double>::quiet_NaN()}, {7.0}};

    const auto m0 = evaluate_lerobot_episode(ep0);
    const auto m1 = evaluate_lerobot_episode(ep1);
    expect(m0.action_valid_ratio == 1.0, "ep0 valid");
    expect(m1.action_invalid_gap_count == 1 && m1.action_raw_count == 1,
           "ep1 first frame stays INVALID_GAP with zero carry-over from ep0");
}

void test_backward_jump_and_invalid_inputs() {
    constexpr int64_t kMs = 1'000'000LL;
    LeRobotEpisodeInput back;
    back.episode_index = 3;
    back.fps = 30.0;
    back.timestamps_ns = {0, 33 * kMs, 10 * kMs, 66 * kMs};
    back.actions = {{0.0}, {1.0}, {2.0}, {3.0}};
    const auto mb = evaluate_lerobot_episode(back);
    expect(!mb.is_monotonic && mb.backward_jumps == 1 && mb.resample_skipped_non_monotonic,
           "backward jump skips resampling cleanly instead of silently sorting");

    LeRobotEpisodeInput bad_dim;
    bad_dim.fps = 30.0;
    bad_dim.timestamps_ns = {0, 33 * kMs};
    bad_dim.actions = {{0.0, 1.0}, {2.0}};
    expect_throws([&]() { (void)evaluate_lerobot_episode(bad_dim); },
                  "inconsistent action dimension rejected");

    LeRobotEpisodeInput bad_fps;
    bad_fps.fps = 0.0;
    expect_throws([&]() { (void)evaluate_lerobot_episode(bad_fps); }, "non-positive fps rejected");
}

} // namespace

int main() {
    test_clean_episode_and_drop_gap_zoh();
    test_zoh_strict_causality_boundaries_and_isolation();
    test_backward_jump_and_invalid_inputs();
    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
