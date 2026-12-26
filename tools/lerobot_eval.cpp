#include "include/adapters/lerobot_metrics.hpp"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace robo_sync::adapters;

std::string fmt_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// 轻量严格 JSON 解析器（仅覆盖 LeRobot NDJSON 桥接契约 schema_version: 1）
class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool eof() {
        skip_ws();
        return pos_ >= s_.size();
    }

    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::invalid_argument("unexpected end of JSON");
        return s_[pos_];
    }

    void expect_char(char c) {
        if (peek() != c) {
            throw std::invalid_argument(std::string("expected '") + c + "' in JSON");
        }
        ++pos_;
    }

    std::string parse_string() {
        expect_char('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::invalid_argument("unterminated escape in JSON string");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: throw std::invalid_argument("unsupported escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::invalid_argument("unterminated JSON string");
    }

    int64_t parse_int64() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw std::invalid_argument("expected integer in JSON");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            throw std::invalid_argument("expected strict integer (not float) in JSON");
        }
        const std::string tok = s_.substr(start, pos_ - start);
        size_t consumed = 0;
        const long long val = std::stoll(tok, &consumed, 10);
        if (consumed != tok.size()) throw std::invalid_argument("invalid int64 token: " + tok);
        return static_cast<int64_t>(val);
    }

    // 解析有限 double 或 null（null 转为 quiet_NaN，供 D01/D02 拒绝插值）
    double parse_double_or_null() {
        skip_ws();
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return std::numeric_limits<double>::quiet_NaN();
        }
        const size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
        bool any_digit = false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            any_digit = true;
            ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                any_digit = true;
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (!any_digit) throw std::invalid_argument("expected number or null in JSON");
        const std::string tok = s_.substr(start, pos_ - start);
        char* endptr = nullptr;
        const double val = std::strtod(tok.c_str(), &endptr);
        if (endptr != tok.c_str() + tok.size() || !std::isfinite(val)) {
            throw std::invalid_argument("invalid finite float token in JSON: " + tok);
        }
        return val;
    }

    std::vector<int64_t> parse_int64_array() {
        expect_char('[');
        std::vector<int64_t> arr;
        if (peek() == ']') {
            ++pos_;
            return arr;
        }
        while (true) {
            arr.push_back(parse_int64());
            char c = peek();
            if (c == ']') {
                ++pos_;
                return arr;
            }
            expect_char(',');
        }
    }

    std::vector<double> parse_double_or_null_array() {
        expect_char('[');
        std::vector<double> arr;
        if (peek() == ']') {
            ++pos_;
            return arr;
        }
        while (true) {
            arr.push_back(parse_double_or_null());
            char c = peek();
            if (c == ']') {
                ++pos_;
                return arr;
            }
            expect_char(',');
        }
    }

    std::vector<std::vector<double>> parse_matrix_or_null() {
        skip_ws();
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return {};
        }
        expect_char('[');
        std::vector<std::vector<double>> mat;
        if (peek() == ']') {
            ++pos_;
            return mat;
        }
        while (true) {
            mat.push_back(parse_double_or_null_array());
            char c = peek();
            if (c == ']') {
                ++pos_;
                return mat;
            }
            expect_char(',');
        }
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skip_value();
                if (peek() == ']') {
                    ++pos_;
                    return;
                }
                expect_char(',');
            }
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                (void)parse_string();
                expect_char(':');
                skip_value();
                if (peek() == '}') {
                    ++pos_;
                    return;
                }
                expect_char(',');
            }
        } else if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
        } else if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
        } else if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
        } else {
            (void)parse_double_or_null();
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
};

LeRobotEpisodeInput parse_episode_line(const std::string& line) {
    MiniJsonParser p(line);
    p.expect_char('{');
    LeRobotEpisodeInput ep;
    bool has_schema = false;
    int64_t schema_version = 0;
    bool has_ep_idx = false;
    bool has_fps = false;
    bool has_ts = false;

    if (p.peek() != '}') {
        while (true) {
            const std::string key = p.parse_string();
            p.expect_char(':');
            if (key == "schema_version") {
                schema_version = p.parse_int64();
                has_schema = true;
            } else if (key == "episode_index") {
                ep.episode_index = p.parse_int64();
                has_ep_idx = true;
            } else if (key == "fps") {
                ep.fps = p.parse_double_or_null();
                has_fps = true;
            } else if (key == "max_gap_ns") {
                const double raw = p.parse_double_or_null();
                ep.max_gap_ns = std::isfinite(raw) ? static_cast<int64_t>(std::llround(raw)) : 0;
            } else if (key == "timestamps_ns") {
                ep.timestamps_ns = p.parse_int64_array();
                has_ts = true;
            } else if (key == "states") {
                ep.states = p.parse_matrix_or_null();
            } else if (key == "actions") {
                ep.actions = p.parse_matrix_or_null();
            } else {
                p.skip_value();
            }

            char c = p.peek();
            if (c == '}') break;
            p.expect_char(',');
        }
    }
    p.expect_char('}');
    if (!p.eof()) throw std::invalid_argument("trailing tokens after JSON object");
    if (!has_schema || schema_version != 1) {
        throw std::invalid_argument("unsupported or missing schema_version (expected 1)");
    }
    if (!has_ep_idx || !has_fps || !has_ts) {
        throw std::invalid_argument("episode bridge JSON missing required fields (episode_index/fps/timestamps_ns)");
    }
    return ep;
}

void write_episode_metrics_json(std::ostream& out, const LeRobotEpisodeMetrics& m) {
    out << "    {"
        << "\"episode_index\":" << m.episode_index
        << ",\"nominal_period_ns\":" << m.nominal_period_ns
        << ",\"max_gap_ns\":" << m.max_gap_ns
        << ",\"total_frames\":" << m.total_frames
        << ",\"valid_intervals\":" << m.valid_intervals
        << ",\"is_monotonic\":" << (m.is_monotonic ? "true" : "false")
        << ",\"backward_jumps\":" << m.backward_jumps
        << ",\"duplicates\":" << m.duplicates
        << ",\"actual_freq_hz\":" << fmt_double(m.actual_freq_hz)
        << ",\"mean_interval_ms\":" << fmt_double(m.mean_interval_ms)
        << ",\"rms_deviation_ms\":" << fmt_double(m.rms_deviation_ms)
        << ",\"max_deviation_ms\":" << fmt_double(m.max_deviation_ms)
        << ",\"estimated_dropped_frames\":" << m.estimated_dropped_frames
        << ",\"drop_gap_count\":" << m.drop_gap_count
        << ",\"peak_sliding_drop_rate\":" << fmt_double(m.peak_sliding_drop_rate)
        << ",\"resample_skipped_non_monotonic\":" << (m.resample_skipped_non_monotonic ? "true" : "false")
        << ",\"target_grid_frames\":" << m.target_grid_frames
        << ",\"has_state\":" << (m.has_state ? "true" : "false")
        << ",\"has_action\":" << (m.has_action ? "true" : "false")
        << ",\"state_raw_count\":" << m.state_raw_count
        << ",\"state_interp_count\":" << m.state_interp_count
        << ",\"state_invalid_gap_count\":" << m.state_invalid_gap_count
        << ",\"action_raw_count\":" << m.action_raw_count
        << ",\"action_zoh_count\":" << m.action_zoh_count
        << ",\"action_invalid_gap_count\":" << m.action_invalid_gap_count
        << ",\"state_valid_ratio\":" << fmt_double(m.state_valid_ratio)
        << ",\"action_valid_ratio\":" << fmt_double(m.action_valid_ratio)
        << ",\"joint_resample_valid_ratio\":" << fmt_double(m.joint_resample_valid_ratio)
        << ",\"zoh_causality_verified\":" << (m.zoh_causality_verified ? "true" : "false")
        << "}";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path in_path;
        std::filesystem::path out_path;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto need_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
                return argv[++i];
            };
            if (arg == "--in-episodes") in_path = need_val(arg);
            else if (arg == "--out-metrics") out_path = need_val(arg);
            else throw std::invalid_argument("unknown argument: " + arg);
        }
        if (in_path.empty() || out_path.empty()) {
            throw std::invalid_argument("usage: lerobot_eval --in-episodes <ndjson> --out-metrics <json>");
        }

        std::ifstream in(in_path);
        if (!in) throw std::runtime_error("cannot open input file: " + in_path.string());

        std::vector<LeRobotEpisodeMetrics> results;
        std::string line;
        size_t line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            const auto first_non_ws = line.find_first_not_of(" \t\r\n");
            if (first_non_ws == std::string::npos) continue;
            try {
                const auto ep = parse_episode_line(line);
                results.push_back(evaluate_lerobot_episode(ep));
            } catch (const std::exception& ex) {
                throw std::runtime_error("line " + std::to_string(line_no) + ": " + ex.what());
            }
        }

        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        std::ofstream out(out_path);
        if (!out) throw std::runtime_error("cannot write output file: " + out_path.string());

        out << "{\n";
        out << "  \"schema_version\": 1,\n";
        out << "  \"version\": \"v0.9.0\",\n";
        out << "  \"episode_count\": " << results.size() << ",\n";
        out << "  \"episodes\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            write_episode_metrics_json(out, results[i]);
            out << (i + 1 < results.size() ? "," : "") << "\n";
        }
        out << "  ]\n";
        out << "}\n";

        std::cout << "LeRobot C++ evaluation completed: episodes=" << results.size() << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[lerobot_eval ERROR] " << ex.what() << '\n';
        return 1;
    }
}
