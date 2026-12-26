#include "include/adapters/euroc_loader.hpp"
#include "include/adapters/euroc_metrics.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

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

std::filesystem::path write_temp_csv(const std::filesystem::path& dir,
                                     const std::string& name,
                                     const std::string& content) {
    const auto p = dir / name;
    std::ofstream out(p, std::ios::binary);
    out << content;
    return p;
}

void test_load_euroc_mini_fixture() {
    const std::filesystem::path mav0 = "tests/fixtures/euroc_mini/mav0";
    const auto ds = load_euroc_mav0(mav0);

    expect(ds.cam0.size() == 51, "cam0 has 51 frames");
    expect(ds.has_cam1 && ds.cam1.size() == 51, "cam1 loaded with 51 frames");
    expect(ds.imu0.size() == 500, "imu0 has 500 frames (1 known drop)");
    expect(ds.has_gt && ds.gt.samples.size() == 461, "gt loaded with 461 frames");
    expect(ds.gt.has_position && ds.gt.has_orientation && ds.gt.has_velocity,
           "gt exposes position, orientation, and velocity");
    // Verify lossless int64 Unix nanosecond timestamp (no float rounding!)
    expect(ds.cam0.front().timestamp_ns == 1403636579763555584LL,
           "exact int64 Unix nanosecond timestamp preserved");
    expect(ds.cam0.front().filename == "1403636579763555584.png",
           "cam0 filename matches timestamp");
}

void test_header_driven_vicon_and_leica_degradation() {
    const auto tmp = std::filesystem::temp_directory_path() / "robo_euroc_loader_test";
    std::filesystem::create_directories(tmp);

    // Vicon-style CSV: CRLF, scientific notation, position + quaternion, NO velocity
    const auto vicon_csv = write_temp_csv(
        tmp, "vicon.csv",
        "#timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], "
        "q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []\r\n"
        "1403636579763555584, 1.5e-2, -2.0e-1, 1.0, 1.0, 0.0, 0.0, 0.0\r\n"
        "1403636579773555585, 2.5e-2, -1.0e-1, 1.1, 0.70710678, 0.0, 0.0, 0.70710678\r\n");
    const auto vicon = load_euroc_gt_csv(vicon_csv, "vicon0");
    expect(vicon.samples.size() == 2, "vicon parsed 2 samples");
    expect(vicon.has_position && vicon.has_orientation && !vicon.has_velocity,
           "vicon detects position+orientation and missing velocity");
    expect(vicon.samples[1].timestamp_ns == 1403636579773555585LL,
           "1ns precision preserved in CRLF timestamp");

    // Leica-style CSV: position only (no orientation, no velocity)
    const auto leica_csv = write_temp_csv(
        tmp, "leica.csv",
        "#timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m]\n"
        "1403636579763555584, 0.1, 0.2, 0.3\n");
    const auto leica = load_euroc_gt_csv(leica_csv, "leica0");
    expect(leica.has_position && !leica.has_orientation && !leica.has_velocity,
           "leica degrades cleanly to position-only");

    // Reordered IMU columns resolved by header name (not fixed index)
    const auto imu_reordered = write_temp_csv(
        tmp, "imu_reordered.csv",
        "#a_RS_S_z [m s^-2],timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y\n"
        "9.81,1403636579763555584,0.1,0.2,0.3,0.4,0.5\n");
    const auto imu = load_euroc_imu_csv(imu_reordered);
    expect(imu.size() == 1 && std::abs(imu[0].data.az - 9.81) < 1e-12 &&
           std::abs(imu[0].data.wx - 0.1) < 1e-12,
           "header-driven IMU column mapping works on reordered columns");

    std::filesystem::remove_all(tmp);
}

void test_malformed_csv_rejections() {
    const auto tmp = std::filesystem::temp_directory_path() / "robo_euroc_loader_bad";
    std::filesystem::create_directories(tmp);

    // 1. Wrong column count
    const auto bad_cols = write_temp_csv(tmp, "bad_cols.csv", "#timestamp [ns],filename\n100\n");
    expect_throws([&]() { load_euroc_camera_csv(bad_cols); }, "wrong column count rejected");

    // 2. Float timestamp (scientific / decimal) rejected
    const auto float_ts = write_temp_csv(tmp, "float_ts.csv", "#timestamp [ns],filename\n1.4e18,a.png\n");
    expect_throws([&]() { load_euroc_camera_csv(float_ts); }, "float timestamp rejected");

    // 3. Overflowing int64 timestamp rejected
    const auto big_ts = write_temp_csv(
        tmp, "big_ts.csv", "#timestamp [ns],filename\n99999999999999999999999,a.png\n");
    expect_throws([&]() { load_euroc_camera_csv(big_ts); }, "int64 overflow timestamp rejected");

    // 4. NaN / Inf IMU field rejected
    const auto nan_imu = write_temp_csv(
        tmp, "nan_imu.csv",
        "#timestamp,w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "100,nan,0,0,0,0,9.8\n");
    expect_throws([&]() { load_euroc_imu_csv(nan_imu); }, "NaN IMU value rejected");

    const auto inf_imu = write_temp_csv(
        tmp, "inf_imu.csv",
        "#timestamp,w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "100,0,0,0,inf,0,9.8\n");
    expect_throws([&]() { load_euroc_imu_csv(inf_imu); }, "Inf IMU value rejected");

    // 5. Invalid zero / non-unit quaternion rejected
    const auto zero_q = write_temp_csv(
        tmp, "zero_q.csv",
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z\n"
        "100,0,0,0,0,0,0,0\n");
    expect_throws([&]() { load_euroc_gt_csv(zero_q); }, "zero quaternion rejected");

    const auto nonunit_q = write_temp_csv(
        tmp, "nonunit_q.csv",
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z\n"
        "100,0,0,0,2.0,0,0,0\n");
    expect_throws([&]() { load_euroc_gt_csv(nonunit_q); }, "non-unit quaternion rejected");

    // 6. Missing directory / file rejected
    expect_throws([&]() { load_euroc_mav0(tmp / "nonexistent"); }, "missing mav0 dir rejected");

    std::filesystem::remove_all(tmp);
}

void test_clock_perturbation_noisy_and_validation() {
    std::vector<int64_t> master_ts;
    master_ts.reserve(200);
    const int64_t t0 = 1403636579763555584LL;
    for (int i = 0; i < 200; ++i) {
        master_ts.push_back(t0 + static_cast<int64_t>(i) * 5'000'000LL);
    }

    const auto noisy = run_clock_perturbation_experiment(
        "noisy_check", master_ts, 35.0, 250.0, false, 0.2, 20261226ULL);
    expect(std::abs(noisy.injected_noise_std_ms - 0.2) < 1e-12, "noisy case records sigma=0.2ms");
    expect(noisy.val_rmse_ms > 0.05 && noisy.val_rmse_ms < 0.40,
           "noisy validation RMSE converges near injected noise floor");
    expect(noisy.offset_error_ms < 0.15, "noisy offset error stays well below 0.15ms");

    expect_throws([&]() {
        (void)run_clock_perturbation_experiment("neg_noise", master_ts, 0.0, 0.0, false, -0.1);
    }, "negative noise_std_ms rejected");
    expect_throws([&]() {
        (void)run_clock_perturbation_experiment(
            "nan_noise", master_ts, 0.0, 0.0, false, std::numeric_limits<double>::quiet_NaN());
    }, "NaN noise_std_ms rejected");
}

} // namespace

int main() {
    test_load_euroc_mini_fixture();
    test_header_driven_vicon_and_leica_degradation();
    test_malformed_csv_rejections();
    test_clock_perturbation_noisy_and_validation();
    std::cout << "Checks: " << checks << ", Failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
