#pragma once

#include "include/calib/resampler.hpp"
#include "include/sync/nearest_neighbor.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace robo_sync::adapters {

struct EurocCameraFrame {
    int64_t timestamp_ns = 0;
    std::string filename;
};

struct EurocImuData {
    double wx = 0.0;
    double wy = 0.0;
    double wz = 0.0;
    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;
};

struct EurocGtData {
    std::array<double, 3> position{0.0, 0.0, 0.0};
    Quaternion orientation{};
    std::array<double, 3> velocity{0.0, 0.0, 0.0};
    bool has_position = false;
    bool has_orientation = false;
    bool has_velocity = false;
};

struct EurocGtStream {
    std::string source_name;
    bool has_position = false;
    bool has_orientation = false;
    bool has_velocity = false;
    std::vector<StampedSample<EurocGtData>> samples;
};

struct EurocDataset {
    std::filesystem::path mav0_dir;
    std::vector<EurocCameraFrame> cam0;
    bool has_cam1 = false;
    std::vector<EurocCameraFrame> cam1;
    std::vector<StampedSample<EurocImuData>> imu0;
    bool has_gt = false;
    EurocGtStream gt;
};

namespace detail {

inline std::string trim_ascii(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

inline std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    size_t pos = 0;
    while (true) {
        const size_t comma = line.find(',', pos);
        if (comma == std::string::npos) {
            fields.push_back(trim_ascii(line.substr(pos)));
            break;
        }
        fields.push_back(trim_ascii(line.substr(pos, comma - pos)));
        pos = comma + 1;
    }
    return fields;
}

// Normalize ETH ASL column header: strip leading '#', drop unit suffix '[...]', lowercase.
inline std::string normalize_header_key(const std::string& raw) {
    std::string s = trim_ascii(raw);
    if (!s.empty() && s.front() == '#') {
        s = trim_ascii(s.substr(1));
    }
    const size_t bracket = s.find('[');
    if (bracket != std::string::npos) {
        s = trim_ascii(s.substr(0, bracket));
    }
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

// Strict int64_t parser: never converts through double; rejects floats, scientific notation, overflow, junk.
inline int64_t parse_strict_int64(const std::string& token, const std::string& ctx) {
    const std::string s = trim_ascii(token);
    if (s.empty()) {
        throw std::invalid_argument(ctx + ": empty integer timestamp");
    }
    size_t idx = 0;
    if (s[idx] == '+' || s[idx] == '-') {
        ++idx;
    }
    if (idx >= s.size()) {
        throw std::invalid_argument(ctx + ": invalid integer timestamp");
    }
    for (size_t i = idx; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
            throw std::invalid_argument(ctx + ": non-integer timestamp token");
        }
    }
    errno = 0;
    char* endptr = nullptr;
    const long long val = std::strtoll(s.c_str(), &endptr, 10);
    if (errno == ERANGE || endptr != s.c_str() + s.size()) {
        throw std::invalid_argument(ctx + ": int64 timestamp overflow");
    }
    return static_cast<int64_t>(val);
}

inline double parse_strict_finite_double(const std::string& token, const std::string& ctx) {
    const std::string s = trim_ascii(token);
    if (s.empty()) {
        throw std::invalid_argument(ctx + ": empty float field");
    }
    errno = 0;
    char* endptr = nullptr;
    const double val = std::strtod(s.c_str(), &endptr);
    if (errno == ERANGE || endptr != s.c_str() + s.size() || !std::isfinite(val)) {
        throw std::invalid_argument(ctx + ": non-finite or malformed float field");
    }
    return val;
}

struct CsvTable {
    std::unordered_map<std::string, size_t> col_index;
    size_t expected_cols = 0;
    std::vector<std::pair<size_t, std::vector<std::string>>> rows; // (1-based line no, fields)
};

inline CsvTable read_asl_csv(const std::filesystem::path& csv_path) {
    std::ifstream in(csv_path);
    if (!in) {
        throw std::runtime_error("failed to open EuRoC CSV: " + csv_path.string());
    }
    CsvTable table;
    std::string line;
    size_t line_no = 0;
    bool header_found = false;

    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::string trimmed = trim_ascii(line);
        if (trimmed.empty()) {
            continue;
        }
        if (trimmed.front() == '#') {
            if (!header_found) {
                const auto hdr = split_csv_line(trimmed);
                table.expected_cols = hdr.size();
                for (size_t c = 0; c < hdr.size(); ++c) {
                    const std::string key = normalize_header_key(hdr[c]);
                    if (!key.empty()) {
                        table.col_index[key] = c;
                    }
                }
                header_found = true;
            }
            continue;
        }

        const auto fields = split_csv_line(trimmed);
        if (!header_found) {
            throw std::invalid_argument(
                csv_path.string() + ": missing '#' header line before data at line " +
                std::to_string(line_no));
        }
        if (fields.size() != table.expected_cols) {
            throw std::invalid_argument(
                csv_path.string() + " line " + std::to_string(line_no) + ": expected " +
                std::to_string(table.expected_cols) + " columns, got " +
                std::to_string(fields.size()));
        }
        table.rows.emplace_back(line_no, fields);
    }

    if (!header_found) {
        throw std::invalid_argument(csv_path.string() + ": empty CSV or missing header");
    }
    return table;
}

inline size_t require_col(const CsvTable& table,
                          const std::vector<std::string>& aliases,
                          const std::string& label,
                          const std::filesystem::path& path) {
    for (const auto& alias : aliases) {
        const auto it = table.col_index.find(alias);
        if (it != table.col_index.end()) {
            return it->second;
        }
    }
    throw std::invalid_argument(path.string() + ": missing required column '" + label + "'");
}

inline bool find_col(const CsvTable& table,
                     const std::vector<std::string>& aliases,
                     size_t& out_idx) {
    for (const auto& alias : aliases) {
        const auto it = table.col_index.find(alias);
        if (it != table.col_index.end()) {
            out_idx = it->second;
            return true;
        }
    }
    return false;
}

} // namespace detail

inline std::vector<EurocCameraFrame> load_euroc_camera_csv(const std::filesystem::path& csv_path) {
    const auto table = detail::read_asl_csv(csv_path);
    const size_t ts_col = detail::require_col(table, {"timestamp"}, "timestamp", csv_path);
    const size_t fn_col = detail::require_col(table, {"filename"}, "filename", csv_path);

    std::vector<EurocCameraFrame> frames;
    frames.reserve(table.rows.size());
    for (const auto& [line_no, fields] : table.rows) {
        const std::string ctx = csv_path.string() + ":" + std::to_string(line_no);
        const int64_t ts = detail::parse_strict_int64(fields[ts_col], ctx);
        const std::string& fname = fields[fn_col];
        if (fname.empty()) {
            throw std::invalid_argument(ctx + ": empty camera filename");
        }
        frames.push_back(EurocCameraFrame{ts, fname});
    }
    return frames;
}

inline std::vector<StampedSample<EurocImuData>> load_euroc_imu_csv(
    const std::filesystem::path& csv_path) {
    const auto table = detail::read_asl_csv(csv_path);
    const size_t ts_col = detail::require_col(table, {"timestamp"}, "timestamp", csv_path);
    const size_t wx_col = detail::require_col(table, {"w_rs_s_x", "wx"}, "w_RS_S_x", csv_path);
    const size_t wy_col = detail::require_col(table, {"w_rs_s_y", "wy"}, "w_RS_S_y", csv_path);
    const size_t wz_col = detail::require_col(table, {"w_rs_s_z", "wz"}, "w_RS_S_z", csv_path);
    const size_t ax_col = detail::require_col(table, {"a_rs_s_x", "ax"}, "a_RS_S_x", csv_path);
    const size_t ay_col = detail::require_col(table, {"a_rs_s_y", "ay"}, "a_RS_S_y", csv_path);
    const size_t az_col = detail::require_col(table, {"a_rs_s_z", "az"}, "a_RS_S_z", csv_path);

    std::vector<StampedSample<EurocImuData>> samples;
    samples.reserve(table.rows.size());
    for (const auto& [line_no, fields] : table.rows) {
        const std::string ctx = csv_path.string() + ":" + std::to_string(line_no);
        const int64_t ts = detail::parse_strict_int64(fields[ts_col], ctx);
        EurocImuData imu;
        imu.wx = detail::parse_strict_finite_double(fields[wx_col], ctx + " wx");
        imu.wy = detail::parse_strict_finite_double(fields[wy_col], ctx + " wy");
        imu.wz = detail::parse_strict_finite_double(fields[wz_col], ctx + " wz");
        imu.ax = detail::parse_strict_finite_double(fields[ax_col], ctx + " ax");
        imu.ay = detail::parse_strict_finite_double(fields[ay_col], ctx + " ay");
        imu.az = detail::parse_strict_finite_double(fields[az_col], ctx + " az");
        samples.push_back(StampedSample<EurocImuData>{ts, imu});
    }
    return samples;
}

inline EurocGtStream load_euroc_gt_csv(const std::filesystem::path& csv_path,
                                       const std::string& source_name = "state_groundtruth_estimate0") {
    const auto table = detail::read_asl_csv(csv_path);
    const size_t ts_col = detail::require_col(table, {"timestamp"}, "timestamp", csv_path);

    size_t px_col = 0, py_col = 0, pz_col = 0;
    const bool has_pos =
        detail::find_col(table, {"p_rs_r_x", "p_rs_r_x_m", "px"}, px_col) &&
        detail::find_col(table, {"p_rs_r_y", "p_rs_r_y_m", "py"}, py_col) &&
        detail::find_col(table, {"p_rs_r_z", "p_rs_r_z_m", "pz"}, pz_col);

    size_t qw_col = 0, qx_col = 0, qy_col = 0, qz_col = 0;
    const bool has_ori =
        detail::find_col(table, {"q_rs_w", "qw"}, qw_col) &&
        detail::find_col(table, {"q_rs_x", "qx"}, qx_col) &&
        detail::find_col(table, {"q_rs_y", "qy"}, qy_col) &&
        detail::find_col(table, {"q_rs_z", "qz"}, qz_col);

    size_t vx_col = 0, vy_col = 0, vz_col = 0;
    const bool has_vel =
        detail::find_col(table, {"v_rs_r_x", "vx"}, vx_col) &&
        detail::find_col(table, {"v_rs_r_y", "vy"}, vy_col) &&
        detail::find_col(table, {"v_rs_r_z", "vz"}, vz_col);

    if (!has_pos && !has_ori) {
        throw std::invalid_argument(
            csv_path.string() + ": GT CSV must contain at least position or orientation columns");
    }

    EurocGtStream stream;
    stream.source_name = source_name;
    stream.has_position = has_pos;
    stream.has_orientation = has_ori;
    stream.has_velocity = has_vel;
    stream.samples.reserve(table.rows.size());

    for (const auto& [line_no, fields] : table.rows) {
        const std::string ctx = csv_path.string() + ":" + std::to_string(line_no);
        const int64_t ts = detail::parse_strict_int64(fields[ts_col], ctx);
        EurocGtData gt;
        gt.has_position = has_pos;
        gt.has_orientation = has_ori;
        gt.has_velocity = has_vel;

        if (has_pos) {
            gt.position = {
                detail::parse_strict_finite_double(fields[px_col], ctx + " px"),
                detail::parse_strict_finite_double(fields[py_col], ctx + " py"),
                detail::parse_strict_finite_double(fields[pz_col], ctx + " pz"),
            };
        }
        if (has_ori) {
            Quaternion q{
                detail::parse_strict_finite_double(fields[qw_col], ctx + " qw"),
                detail::parse_strict_finite_double(fields[qx_col], ctx + " qx"),
                detail::parse_strict_finite_double(fields[qy_col], ctx + " qy"),
                detail::parse_strict_finite_double(fields[qz_col], ctx + " qz"),
            };
            const double norm = q.norm();
            if (!std::isfinite(norm) || !(norm > 0.0) || std::abs(norm - 1.0) > 1e-2) {
                throw std::invalid_argument(ctx + ": invalid non-unit quaternion");
            }
            gt.orientation = q.normalized();
        }
        if (has_vel) {
            gt.velocity = {
                detail::parse_strict_finite_double(fields[vx_col], ctx + " vx"),
                detail::parse_strict_finite_double(fields[vy_col], ctx + " vy"),
                detail::parse_strict_finite_double(fields[vz_col], ctx + " vz"),
            };
        }
        stream.samples.push_back(StampedSample<EurocGtData>{ts, gt});
    }
    return stream;
}

inline EurocDataset load_euroc_mav0(const std::filesystem::path& mav0_dir) {
    if (!std::filesystem::is_directory(mav0_dir)) {
        throw std::runtime_error("EuRoC mav0 directory does not exist: " + mav0_dir.string());
    }
    EurocDataset ds;
    ds.mav0_dir = mav0_dir;
    ds.cam0 = load_euroc_camera_csv(mav0_dir / "cam0" / "data.csv");
    ds.imu0 = load_euroc_imu_csv(mav0_dir / "imu0" / "data.csv");

    const auto cam1_csv = mav0_dir / "cam1" / "data.csv";
    if (std::filesystem::is_regular_file(cam1_csv)) {
        ds.cam1 = load_euroc_camera_csv(cam1_csv);
        ds.has_cam1 = true;
    }

    const std::vector<std::pair<std::string, std::filesystem::path>> gt_candidates = {
        {"state_groundtruth_estimate0", mav0_dir / "state_groundtruth_estimate0" / "data.csv"},
        {"vicon0", mav0_dir / "vicon0" / "data.csv"},
        {"leica0", mav0_dir / "leica0" / "data.csv"},
    };
    for (const auto& [name, path] : gt_candidates) {
        if (std::filesystem::is_regular_file(path)) {
            ds.gt = load_euroc_gt_csv(path, name);
            ds.has_gt = true;
            break;
        }
    }
    return ds;
}

} // namespace robo_sync::adapters
