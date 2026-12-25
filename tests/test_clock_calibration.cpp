#include "include/calib/clock_calibration.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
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

template <typename ExType, typename Fn>
void check_throws(Fn&& fn, const std::string& message) {
    ++checks;
    try {
        fn();
        ++failures;
        std::cerr << "FAIL (expected exception): " << message << '\n';
    } catch (const ExType&) {
    } catch (...) {
        ++failures;
        std::cerr << "FAIL (unexpected exception type): " << message << '\n';
    }
}

// L1 边界校验：样本数 < 2、长度不等、全相等 slave_ts (sum dx^2 == 0)、未 fit 调用、极值防溢出
void test_l1_boundaries_and_overflow() {
    LinearClockCalibrator cal;
    check(!cal.is_fitted(), "L1: calibrator starts unfitted");
    check_throws<std::logic_error>(
        [&]() { (void)cal.transform(0); },
        "L1: transform before fit must throw std::logic_error");

    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{}, std::vector<int64_t>{}); },
        "L1: 0 samples must throw std::invalid_argument");
    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{100}, std::vector<int64_t>{100}); },
        "L1: 1 sample (< 2) must throw std::invalid_argument");
    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{1, 2}, std::vector<int64_t>{1, 2, 3}); },
        "L1: mismatched lengths must throw std::invalid_argument");
    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{50, 50, 50}, std::vector<int64_t>{10, 20, 30}); },
        "L1: identical slave_ts (sum dx^2 == 0) must throw std::invalid_argument");

    // P2: 零斜率与负斜率必须拒绝，且保持未拟合状态
    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{10, 20, 30}, std::vector<int64_t>{100, 100, 100}); },
        "L1: zero slope (constant master_ts) must throw std::invalid_argument");
    check_throws<std::invalid_argument>(
        [&]() { (void)cal.fit(std::vector<int64_t>{10, 20, 30}, std::vector<int64_t>{300, 200, 100}); },
        "L1: negative slope (reversing master_ts) must throw std::invalid_argument");
    check(!cal.is_fitted(), "L1: failed fit must not mark calibrator as fitted");

    // P1: 恒等时钟极值跨度映射验证（不得在中间差值处提前饱和为 -1）
    const int64_t kMax = std::numeric_limits<int64_t>::max();
    const int64_t kMin = std::numeric_limits<int64_t>::min();
    LinearClockCalibrator identity_cal;
    const auto id_res = identity_cal.fit(
        std::vector<int64_t>{kMin, kMax}, std::vector<int64_t>{kMin, kMax});
    check(std::abs(id_res.slope - 1.0) < 1e-12 &&
          identity_cal.transform(kMin) == kMin &&
          identity_cal.transform(kMax) == kMax,
          "L1 P1: identity fit on {INT64_MIN, INT64_MAX} preserves full 2^64-1 span in transform");

    // C01 饱和防溢出验证
    check(apply_fixed_offset(kMax, 100) == kMax, "L1 C01: INT64_MAX + 100 saturates to INT64_MAX");
    check(apply_fixed_offset(kMin, -100) == kMin, "L1 C01: INT64_MIN - 100 saturates to INT64_MIN");
    check(apply_fixed_offset(-1, kMin) == kMin, "L1 C01: -1 + INT64_MIN saturates to INT64_MIN");
    check(apply_fixed_offset(kMax, kMin) == -1, "L1 C01: INT64_MAX + INT64_MIN == -1 without UB");
}

// L2 T07 固定时钟偏移：注入 +50ms 偏移，验证 C01 补偿后误差归零
void test_l2_t07_fixed_offset() {
    constexpr int64_t kMs = 1'000'000;
    constexpr int64_t kOffsetNs = 50 * kMs;

    std::vector<int64_t> master_ts;
    std::vector<int64_t> slave_ts;
    std::vector<StampedSample<int>> slave_samples;
    for (int i = 0; i < 100; ++i) {
        const int64_t m_ts = static_cast<int64_t>(i) * 10 * kMs;
        master_ts.push_back(m_ts);
        slave_ts.push_back(m_ts + kOffsetNs);
        slave_samples.push_back({m_ts + kOffsetNs, i});
    }

    // 原地补偿 -50ms
    apply_fixed_offset(slave_ts, -kOffsetNs);
    apply_fixed_offset(slave_samples, -kOffsetNs);

    bool all_zero_err = true;
    for (size_t i = 0; i < master_ts.size(); ++i) {
        if (slave_ts[i] != master_ts[i] || slave_samples[i].timestamp_ns != master_ts[i]) {
            all_zero_err = false;
            break;
        }
    }
    check(all_zero_err, "T07: C01 apply_fixed_offset eliminates +50ms fixed offset to exact 0 error");
}

// L3 T08 时钟漂移：60 秒数据、每分钟漂移 +15ms (a = 1 + 2.5e-4)，含随机噪声 + Unix 纪元高精度验证
void test_l3_t08_clock_drift_and_epoch_precision() {
    constexpr int64_t kMs = 1'000'000;
    constexpr double kTrueSlope = 1.0 + 2.5e-4; // 每 60s 漂移 +15ms (250 ppm)
    constexpr int64_t kTrueOffsetNs = 12 * kMs;

    std::mt19937 rng(0xC02u);
    std::uniform_real_distribution<double> noise_ns(-150'000.0, 150'000.0); // ±0.15ms 测量噪声

    std::vector<int64_t> slave_ts;
    std::vector<int64_t> master_noisy_ts;
    std::vector<int64_t> master_true_ts;
    slave_ts.reserve(601);
    master_noisy_ts.reserve(601);
    master_true_ts.reserve(601);

    for (int i = 0; i <= 600; ++i) { // 0s ~ 60s, 10Hz
        const int64_t s_ts = static_cast<int64_t>(i) * 100 * kMs;
        const double true_m = kTrueSlope * static_cast<double>(s_ts) + static_cast<double>(kTrueOffsetNs);
        const int64_t m_true_i = static_cast<int64_t>(std::llround(true_m));
        const int64_t m_noisy_i = static_cast<int64_t>(std::llround(true_m + noise_ns(rng)));
        slave_ts.push_back(s_ts);
        master_true_ts.push_back(m_true_i);
        master_noisy_ts.push_back(m_noisy_i);
    }

    LinearClockCalibrator cal;
    const ClockCalibrationResult res = cal.fit(slave_ts, master_noisy_ts);
    check(cal.is_fitted() && res.sample_count == 601, "T08: fitted 601 samples");
    check(std::abs(res.slope - kTrueSlope) < 5e-6, "T08: recovered slope matches 1 + 2.5e-4 within 5e-6");
    check(std::abs(res.drift_ppm - 250.0) < 5.0, "T08: recovered drift_ppm is close to 250 ppm");
    check(res.rmse_ms < 0.15, "T08: fit RMSE converges to measurement noise level (< 0.15ms)");
    check(res.max_abs_error_ms < 0.25, "T08: max residual error within noise bound (< 0.25ms)");

    // 验证 transform 映射到真实无噪声主时钟的精度
    int64_t max_transform_err_ns = 0;
    for (size_t i = 0; i < slave_ts.size(); ++i) {
        const int64_t mapped = cal.transform(slave_ts[i]);
        const int64_t err = std::abs(mapped - master_true_ts[i]);
        if (err > max_transform_err_ns) {
            max_transform_err_ns = err;
        }
    }
    check(max_transform_err_ns < 50'000, "T08: transformed timestamps match true master clock within 0.05ms");

    // Unix 纳秒纪元时间戳 (~1.7e18 ns) + StampedSample 投影高精度验证
    constexpr int64_t kEpochBase = 1'700'000'000'000'000'000LL;
    std::vector<StampedSample<int>> epoch_slave;
    std::vector<StampedSample<int>> epoch_master;
    for (int i = 0; i <= 60; ++i) {
        const int64_t dt = static_cast<int64_t>(i) * 1'000'000'000LL; // 0..60s
        const int64_t s = kEpochBase + dt;
        // 精确线性漂移: +250 ppm => 每秒 +250,000 ns
        const int64_t m = kEpochBase + 5 * kMs + dt + static_cast<int64_t>(i) * 250'000LL;
        epoch_slave.push_back({s, i});
        epoch_master.push_back({m, i});
    }
    LinearClockCalibrator epoch_cal;
    const auto epoch_res = epoch_cal.fit(epoch_slave, epoch_master);
    check(epoch_res.rmse_ms < 1e-6 && epoch_res.max_abs_error_ms < 1e-6,
          "T08 epoch: anchored centering keeps sub-nanosecond precision at 1.7e18 ns");
    check(std::abs(epoch_cal.transform(epoch_slave[60].timestamp_ns) - epoch_master[60].timestamp_ns) <= 1,
          "T08 epoch: transform at 1.7e18 ns is accurate within 1 ns");

    // P2: 纪元时间戳 +1ns 截距精度验证（即使在 64-bit long double 平台上也不丢失 1ns）
    const std::vector<int64_t> epoch_1ns_slave = {
        kEpochBase, kEpochBase + 1'000'000'000LL, kEpochBase + 2'000'000'000LL
    };
    const std::vector<int64_t> epoch_1ns_master = {
        kEpochBase + 1, kEpochBase + 1'000'000'001LL, kEpochBase + 2'000'000'001LL
    };
    LinearClockCalibrator one_ns_cal;
    const auto one_ns_res = one_ns_cal.fit(epoch_1ns_slave, epoch_1ns_master);
    check(std::abs(one_ns_res.slope - 1.0) < 1e-12 &&
          std::abs(one_ns_res.offset_ns - 1.0) < 1e-9 &&
          one_ns_cal.transform(epoch_1ns_slave[2]) == epoch_1ns_master[2],
          "T08 P2: epoch + 1ns preserves exact 1.0 ns intercept on 64-bit long double platforms");
}

} // namespace

int main() {
    test_l1_boundaries_and_overflow();
    test_l2_t07_fixed_offset();
    test_l3_t08_clock_drift_and_epoch_precision();

    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
