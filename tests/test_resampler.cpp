#include "include/calib/resampler.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace robo_sync;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

bool near(double a, double b, double eps = 1e-6) {
    return std::abs(a - b) < eps;
}

template <typename Fn>
void check_throws_invalid_arg(Fn&& fn, const std::string& message) {
    ++checks;
    try {
        fn();
        ++failures;
        std::cerr << "FAIL (expected std::invalid_argument): " << message << '\n';
    } catch (const std::invalid_argument&) {
    } catch (...) {
        ++failures;
        std::cerr << "FAIL (unexpected exception type): " << message << '\n';
    }
}

// D01 线性插值 + D05 最大插值间隔约束
void test_d01_linear_and_d05_max_gap() {
    constexpr int64_t kMs = 1'000'000;

    // 标量 double
    const auto r_mid = interpolate_linear<double>(15 * kMs, 10 * kMs, 2.0, 20 * kMs, 6.0, 20 * kMs);
    check(r_mid.is_valid && r_mid.quality == ResampleQuality::INTERPOLATED &&
          near(r_mid.value, 4.0) && r_mid.gap_ns == 10 * static_cast<uint64_t>(kMs),
          "D01 scalar linear midpoint interpolation");

    // t0 == t1 直接返回 v0 (RAW)
    const auto r_same = interpolate_linear<double>(10 * kMs, 10 * kMs, 3.5, 10 * kMs, 9.9, 20 * kMs);
    check(r_same.is_valid && r_same.quality == ResampleQuality::RAW && near(r_same.value, 3.5),
          "D01 t0 == t1 returns v0 as RAW");

    // 精确命中右端点返回 v1 (RAW)
    const auto r_right = interpolate_linear<double>(20 * kMs, 10 * kMs, 2.0, 20 * kMs, 6.0, 20 * kMs);
    check(r_right.is_valid && r_right.quality == ResampleQuality::RAW && near(r_right.value, 6.0),
          "D01 exact right endpoint returns v1 as RAW");

    // D05 超出 max_gap_ns 拒绝插值
    const auto r_gap = interpolate_linear<double>(50 * kMs, 0, 0.0, 100 * kMs, 10.0, 50 * kMs);
    check(!r_gap.is_valid && r_gap.quality == ResampleQuality::INVALID_GAP &&
          r_gap.gap_ns == 100 * static_cast<uint64_t>(kMs),
          "D05 gap > max_gap_ns rejects interpolation with INVALID_GAP");

    // 动态数组 std::vector<double>（关节角）
    const std::vector<double> q0 = {0.0, 1.0, -2.0};
    const std::vector<double> q1 = {4.0, 5.0, 2.0};
    const auto r_vec = interpolate_linear(125, 100, q0, 200, q1, 200);
    check(r_vec.is_valid && r_vec.quality == ResampleQuality::INTERPOLATED &&
          r_vec.value.size() == 3 &&
          near(r_vec.value[0], 1.0) && near(r_vec.value[1], 2.0) && near(r_vec.value[2], -1.0),
          "D01 std::vector<double> joint-angle interpolation");

    // 固定维 std::array<double, 2>
    const std::array<double, 2> a0 = {10.0, 20.0};
    const std::array<double, 2> a1 = {20.0, 40.0};
    const auto r_arr = interpolate_linear(150, 100, a0, 200, a1, 200);
    check(r_arr.is_valid && near(r_arr.value[0], 15.0) && near(r_arr.value[1], 30.0),
          "D01 std::array<double, N> interpolation");

    // 维度不匹配抛异常
    check_throws_invalid_arg(
        [&]() { (void)interpolate_linear(150, 100, std::vector<double>{1.0}, 200, q1, 200); },
        "D01 mismatched vector dimensions must throw");

    // D05 精确边界：gap == max_gap_ns 有效，gap == max_gap_ns + 1 无效
    const auto r_exact_gap = interpolate_linear<double>(50 * kMs, 0, 0.0, 100 * kMs, 10.0, 100 * kMs);
    check(r_exact_gap.is_valid && r_exact_gap.quality == ResampleQuality::INTERPOLATED && near(r_exact_gap.value, 5.0),
          "D05 gap == max_gap_ns is valid");
    const auto r_over_gap = interpolate_linear<double>(50 * kMs, 0, 0.0, 100 * kMs + 1, 10.0, 100 * kMs);
    check(!r_over_gap.is_valid && r_over_gap.quality == ResampleQuality::INVALID_GAP,
          "D05 gap == max_gap_ns + 1 is rejected as INVALID_GAP");

    // P1: 大间隙下精确命中左右端点必须返回 RAW（与批量重采样一致）
    const auto r_large_left = interpolate_linear<double>(0, 0, 2.5, 100 * kMs, 8.5, 10 * kMs);
    check(r_large_left.is_valid && r_large_left.quality == ResampleQuality::RAW &&
          near(r_large_left.value, 2.5) && r_large_left.gap_ns == 0,
          "P1 large gap exact left endpoint hit returns RAW");
    const auto r_large_right = interpolate_linear<double>(100 * kMs, 0, 2.5, 100 * kMs, 8.5, 10 * kMs);
    check(r_large_right.is_valid && r_large_right.quality == ResampleQuality::RAW &&
          near(r_large_right.value, 8.5) && r_large_right.gap_ns == 0,
          "P1 large gap exact right endpoint hit returns RAW");

    // P2: 标量/数组/向量极值 (-DBL_MAX 与 +DBL_MAX) 防溢出插值
    const double dmax = std::numeric_limits<double>::max();
    const auto r_ext_scalar = interpolate_linear<double>(50, 0, -dmax, 100, dmax, 200);
    check(r_ext_scalar.is_valid && std::isfinite(r_ext_scalar.value) && near(r_ext_scalar.value, 0.0),
          "P2 scalar -DBL_MAX..+DBL_MAX midpoint does not overflow to inf");
    const auto r_ext_same = interpolate_linear<double>(30, 0, dmax, 100, dmax, 200);
    check(r_ext_same.is_valid && std::isfinite(r_ext_same.value) && r_ext_same.value == dmax,
          "P2 scalar DBL_MAX..DBL_MAX stays finite");
    const std::array<double, 2> ext_arr0 = {-dmax, dmax};
    const std::array<double, 2> ext_arr1 = {dmax, dmax};
    const auto r_ext_arr = interpolate_linear(50, 0, ext_arr0, 100, ext_arr1, 200);
    check(r_ext_arr.is_valid && near(r_ext_arr.value[0], 0.0) && r_ext_arr.value[1] == dmax,
          "P2 std::array extreme midpoint stays finite");
    const std::vector<double> ext_vec0 = {-dmax, dmax};
    const std::vector<double> ext_vec1 = {dmax, -dmax};
    const auto r_ext_vec = interpolate_linear(50, 0, ext_vec0, 100, ext_vec1, 200);
    check(r_ext_vec.is_valid && near(r_ext_vec.value[0], 0.0) && near(r_ext_vec.value[1], 0.0),
          "P2 std::vector extreme midpoint stays finite");

    // P2: 非有限输入 (NaN / +inf / -inf) 必须标记为 is_valid=false, INVALID_GAP
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const auto r_nan = interpolate_linear<double>(50, 0, qnan, 100, 1.0, 200);
    check(!r_nan.is_valid && r_nan.quality == ResampleQuality::INVALID_GAP,
          "P2 scalar NaN input rejected as INVALID_GAP");
    const auto r_inf = interpolate_linear<double>(50, 0, 0.0, 100, pinf, 200);
    check(!r_inf.is_valid && r_inf.quality == ResampleQuality::INVALID_GAP,
          "P2 scalar +inf input rejected as INVALID_GAP");
    const auto r_arr_nan = interpolate_linear(
        50, 0, std::array<double, 2>{1.0, qnan}, 100, std::array<double, 2>{2.0, 3.0}, 200);
    check(!r_arr_nan.is_valid && r_arr_nan.quality == ResampleQuality::INVALID_GAP,
          "P2 std::array NaN element rejected as INVALID_GAP");
    const auto r_vec_inf = interpolate_linear(
        50, 0, std::vector<double>{1.0, -pinf}, 100, std::vector<double>{2.0, 3.0}, 200);
    check(!r_vec_inf.is_valid && r_vec_inf.quality == ResampleQuality::INVALID_GAP,
          "P2 std::vector -inf element rejected as INVALID_GAP");

    // 极值跨度防溢出（INT64_MIN 到 INT64_MAX 跨度超过 INT64_MAX，拒绝插值且无 UB）
    const auto r_ext = interpolate_linear<double>(
        0, std::numeric_limits<int64_t>::min(), 0.0,
        std::numeric_limits<int64_t>::max(), 1.0, std::numeric_limits<int64_t>::max());
    check(!r_ext.is_valid && r_ext.quality == ResampleQuality::INVALID_GAP &&
          r_ext.gap_ns == std::numeric_limits<uint64_t>::max(),
          "D05 extreme INT64_MIN..INT64_MAX span rejected safely without UB");
}

// D02 零阶保持（ZOH）
void test_d02_zero_order_hold() {
    constexpr int64_t kMs = 1'000'000;

    // 精确命中 -> RAW
    const auto r_raw = zero_order_hold<int>(10 * kMs, 10 * kMs, 42, 20 * kMs);
    check(r_raw.is_valid && r_raw.quality == ResampleQuality::RAW && r_raw.value == 42 && r_raw.gap_ns == 0,
          "D02 exact timestamp returns RAW");

    // 因果保持 -> ZOH
    const auto r_zoh = zero_order_hold<int>(25 * kMs, 10 * kMs, 42, 20 * kMs);
    check(r_zoh.is_valid && r_zoh.quality == ResampleQuality::ZOH && r_zoh.value == 42 &&
          r_zoh.gap_ns == 15 * static_cast<uint64_t>(kMs),
          "D02 historical frame within max_gap_ns returns ZOH");

    // 违反因果性 (t < t0) -> INVALID_GAP
    const auto r_future = zero_order_hold<int>(5 * kMs, 10 * kMs, 42, 20 * kMs);
    check(!r_future.is_valid && r_future.quality == ResampleQuality::INVALID_GAP,
          "D02 non-causal t < t0 rejected");

    // 超出 max_gap_ns -> INVALID_GAP
    const auto r_stale = zero_order_hold<int>(35 * kMs, 10 * kMs, 42, 20 * kMs);
    check(!r_stale.is_valid && r_stale.quality == ResampleQuality::INVALID_GAP,
          "D02 stale historical frame > max_gap_ns rejected");
}

// D04 四元数 SLERP（含最短路径翻转与 NLERP 退化）
void test_d04_quaternion_slerp() {
    constexpr double kPi = 3.14159265358979323846;

    // 绕 Z 轴 0° 到 90° 插值，alpha=0.5 应得到绕 Z 轴 45°
    const Quaternion q0{1.0, 0.0, 0.0, 0.0};
    const Quaternion q1{std::cos(kPi / 4.0), 0.0, 0.0, std::sin(kPi / 4.0)}; // 90 deg
    const Quaternion q_mid = slerp_quaternion(q0, q1, 0.5);
    check(near(q_mid.norm(), 1.0, 1e-12) &&
          near(q_mid.w, std::cos(kPi / 8.0), 1e-9) &&
          near(q_mid.z, std::sin(kPi / 8.0), 1e-9),
          "D04 SLERP 0..90 deg at alpha=0.5 yields 45 deg unit quaternion");

    // 最短路径：对 q1 取反（dot < 0），结果应表示同一 45° 旋转（且 w > 0）
    const Quaternion q1_neg{-q1.w, -q1.x, -q1.y, -q1.z};
    const Quaternion q_short = slerp_quaternion(q0, q1_neg, 0.5);
    check(near(q_short.norm(), 1.0, 1e-12) &&
          near(std::abs(Quaternion::dot(q_short, q_mid)), 1.0, 1e-9),
          "D04 SLERP flips negated quaternion to take shortest spherical path");

    // 极小夹角退化为 NLERP（dot > 1 - 1e-6），不出现 NaN 且保持单位范数
    const Quaternion q_tiny{std::cos(1e-5), 0.0, 0.0, std::sin(1e-5)};
    const Quaternion q_nlerp = slerp_quaternion(q0, q_tiny, 0.5);
    check(std::isfinite(q_nlerp.w) && std::isfinite(q_nlerp.z) &&
          near(q_nlerp.norm(), 1.0, 1e-12) &&
          near(q_nlerp.z, std::sin(0.5e-5), 1e-9),
          "D04 near-identical quaternions fall back to NLERP without NaN");

    // 零范数四元数抛异常
    check_throws_invalid_arg(
        []() { (void)slerp_quaternion(Quaternion{0, 0, 0, 0}, Quaternion{1, 0, 0, 0}, 0.5); },
        "D04 zero-norm quaternion must throw");

    // P1 & P2: interpolate_slerp 大间隙端点命中返回 RAW，非有限四元数返回 INVALID_GAP
    const auto s_left = interpolate_slerp(0, 0, q0, 1000, q1, 10);
    check(s_left.is_valid && s_left.quality == ResampleQuality::RAW && s_left.gap_ns == 0,
          "P1 SLERP large gap exact left endpoint returns RAW");
    const auto s_right = interpolate_slerp(1000, 0, q0, 1000, q1, 10);
    check(s_right.is_valid && s_right.quality == ResampleQuality::RAW && s_right.gap_ns == 0,
          "P1 SLERP large gap exact right endpoint returns RAW");
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const auto s_nan = interpolate_slerp(5, 0, Quaternion{qnan, 0, 0, 0}, 10, q1, 20);
    check(!s_nan.is_valid && s_nan.quality == ResampleQuality::INVALID_GAP,
          "P2 SLERP NaN quaternion rejected as INVALID_GAP");
}

// D03 统一时间序列重采样（30Hz 均匀目标时间轴 + 质量标签 + 异常边界）
void test_d03_unified_resampler() {
    constexpr int64_t kMs = 1'000'000;

    check_throws_invalid_arg(
        []() { TimeSeriesResampler bad(-1); },
        "D03 negative max_gap_ns must throw");

    const TimeSeriesResampler resampler(25 * kMs); // 最大允许跨度 25ms

    // 乱序源序列抛异常
    check_throws_invalid_arg(
        [&]() {
            const std::vector<StampedSample<double>> unsorted = {{20 * kMs, 2.0}, {10 * kMs, 1.0}};
            (void)resampler.resample(unsorted, {15 * kMs}, ResampleMode::Linear);
        },
        "D03 unsorted source sequence must throw");

    // 构造 100Hz (10ms) 源序列，但在 40ms -> 100ms 间存在 60ms 大丢帧间隙 (> 25ms)
    const std::vector<StampedSample<double>> source = {
        {0, 0.0}, {10 * kMs, 1.0}, {20 * kMs, 2.0}, {30 * kMs, 3.0}, {40 * kMs, 4.0},
        {100 * kMs, 10.0}, {110 * kMs, 11.0}
    };

    // 目标时间轴（含越界前、精确命中、插值、大丢帧间隙内、越界后）
    const std::vector<int64_t> targets = {
        -5 * kMs,   // < first -> INVALID_GAP
        0,          // exact -> RAW (0.0)
        33 * kMs,   // 30..40ms -> INTERPOLATED (3.3)
        66 * kMs,   // 40..100ms (gap=60ms > 25ms) -> INVALID_GAP
        105 * kMs,  // 100..110ms -> INTERPOLATED (10.5)
        120 * kMs   // > last -> INVALID_GAP
    };

    const auto lin_res = resampler.resample(source, targets, ResampleMode::Linear);
    check(lin_res.size() == targets.size(), "D03 Linear: output size matches target timeline");
    check(!lin_res[0].is_valid && lin_res[0].quality == ResampleQuality::INVALID_GAP,
          "D03 Linear: before-start target is INVALID_GAP");
    check(lin_res[1].is_valid && lin_res[1].quality == ResampleQuality::RAW && near(lin_res[1].value, 0.0),
          "D03 Linear: exact match tagged RAW");
    check(lin_res[2].is_valid && lin_res[2].quality == ResampleQuality::INTERPOLATED && near(lin_res[2].value, 3.3),
          "D03 Linear: in-gap target tagged INTERPOLATED with accurate value");
    check(!lin_res[3].is_valid && lin_res[3].quality == ResampleQuality::INVALID_GAP,
          "D03 Linear: target inside 60ms drop gap rejected as INVALID_GAP");
    check(lin_res[4].is_valid && lin_res[4].quality == ResampleQuality::INTERPOLATED && near(lin_res[4].value, 10.5),
          "D03 Linear: post-gap target recovers as INTERPOLATED");
    check(!lin_res[5].is_valid && lin_res[5].quality == ResampleQuality::INVALID_GAP,
          "D03 Linear: after-end target is INVALID_GAP");

    // ZOH 模式对离散控制指令 (int) 重采样
    const std::vector<StampedSample<int>> actions = {
        {0, 1}, {30 * kMs, 2}, {100 * kMs, 3}
    };
    const auto zoh_res = resampler.resample(actions, targets, ResampleMode::ZeroOrderHold);
    check(!zoh_res[0].is_valid && zoh_res[0].quality == ResampleQuality::INVALID_GAP,
          "D03 ZOH: before-start is INVALID_GAP");
    check(zoh_res[1].is_valid && zoh_res[1].quality == ResampleQuality::RAW && zoh_res[1].value == 1,
          "D03 ZOH: exact match is RAW");
    check(zoh_res[2].is_valid && zoh_res[2].quality == ResampleQuality::ZOH && zoh_res[2].value == 2,
          "D03 ZOH: 33ms holds 30ms action=2 (gap=3ms <= 25ms)");
    check(!zoh_res[3].is_valid && zoh_res[3].quality == ResampleQuality::INVALID_GAP,
          "D03 ZOH: 66ms stale from 30ms (gap=36ms > 25ms) rejected as INVALID_GAP");
    check(zoh_res[4].is_valid && zoh_res[4].quality == ResampleQuality::ZOH && zoh_res[4].value == 3,
          "D03 ZOH: 105ms holds 100ms action=3");
    check(zoh_res[5].is_valid && zoh_res[5].quality == ResampleQuality::ZOH && zoh_res[5].value == 3,
          "D03 ZOH: 120ms holds 100ms action=3 (gap=20ms <= 25ms)");

    // SLERP 模式批量重采样四元数
    constexpr double kPi = 3.14159265358979323846;
    const std::vector<StampedSample<Quaternion>> poses = {
        {0, Quaternion{1.0, 0.0, 0.0, 0.0}},
        {20 * kMs, Quaternion{std::cos(kPi / 4.0), 0.0, 0.0, std::sin(kPi / 4.0)}}
    };
    const auto slerp_res = resampler.resample(poses, {0, 10 * kMs, 20 * kMs}, ResampleMode::Slerp);
    check(slerp_res.size() == 3 &&
          slerp_res[0].quality == ResampleQuality::RAW &&
          slerp_res[1].quality == ResampleQuality::INTERPOLATED &&
          near(slerp_res[1].value.w, std::cos(kPi / 8.0), 1e-9) &&
          slerp_res[2].quality == ResampleQuality::RAW,
          "D03 Slerp: batch quaternion resampling produces RAW and INTERPOLATED");
}

} // namespace

int main() {
    test_d01_linear_and_d05_max_gap();
    test_d02_zero_order_hold();
    test_d04_quaternion_slerp();
    test_d03_unified_resampler();

    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
