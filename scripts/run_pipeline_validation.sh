#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-tests}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/test-reports}"
REPORT_FILE="${REPORT_FILE:-$REPORT_DIR/pipeline-validation-$(date '+%Y%m%d-%H%M%S').md}"
BUILD_JOBS="${BUILD_JOBS:-2}"

mkdir -p "$BUILD_DIR" "$REPORT_DIR" "$(dirname "$REPORT_FILE")"
RUN_AT="$(date '+%Y-%m-%d %H:%M:%S %Z')"

L12_LOG="$BUILD_DIR/validation_l1_l2.log"
L3_LOG="$BUILD_DIR/validation_l3.log"
L4_LOG="$BUILD_DIR/validation_l4.log"
PY_LOG="$BUILD_DIR/validation_python_all.log"
: > "$L12_LOG"
: > "$L3_LOG"
: > "$L4_LOG"
: > "$PY_LOG"

OVERALL_EXIT=0

echo "=== [1/5] Configure & Build ==="
if ! cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DBUILD_TESTING=ON -DROBO_REQUIRE_PYTHON_TESTS=ON -DCMAKE_BUILD_TYPE=Release; then
    echo "CMake configure failed"
    exit 1
fi
if ! cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS"; then
    echo "CMake build failed"
    exit 1
fi

echo "=== [2/5] L1 / L2 C++ Unit Suites ==="
L12_STATUS="PASS"
if ! ctest --test-dir "$BUILD_DIR" -L unit --no-tests=error --output-on-failure 2>&1 | tee "$L12_LOG"; then
    L12_STATUS="FAIL"
    OVERALL_EXIT=1
fi

echo "=== [3/5] L3 C++ Fault Injection Suites (T01-T11 + COMBO) ==="
L3_STATUS="PASS"
if ! ctest --test-dir "$BUILD_DIR" -L L3 --no-tests=error --output-on-failure 2>&1 | tee "$L3_LOG"; then
    L3_STATUS="FAIL"
    OVERALL_EXIT=1
fi

echo "=== [4/5] L4 End-to-End C++ -> JSON -> Python Pipeline ==="
L4_STATUS="PASS"
if ! ctest --test-dir "$BUILD_DIR" -L L4 --no-tests=error --output-on-failure --verbose 2>&1 | tee "$L4_LOG"; then
    L4_STATUS="FAIL"
    OVERALL_EXIT=1
fi

echo "=== [5/5] Full Python Unit + E2E Suite ==="
PY_STATUS="PASS"
if ! ROBO_PIPELINE_HARNESS="$BUILD_DIR/pipeline_harness" ROBO_REQUIRE_HARNESS=1 \
    python3 -m unittest discover -s "$ROOT_DIR/python/tests" -v 2>&1 | tee "$PY_LOG"; then
    PY_STATUS="FAIL"
    OVERALL_EXIT=1
fi

scenario_l3_state() {
    local sc="$1"
    if grep -q "pipeline.L3.${sc} .*Passed" "$L3_LOG"; then
        echo "PASS"
    else
        echo "FAIL"
    fi
}

scenario_l4_state() {
    local pattern="$1"
    if grep -q "${pattern}.*\.\.\. ok" "$L4_LOG"; then
        echo "PASS"
    else
        echo "FAIL"
    fi
}

{
    printf '# 全链路流水线验证报告（L1–L4 & T01–T11）\n\n'
    printf -- '- 执行时间：%s\n' "$RUN_AT"
    printf -- '- 构建目录：`%s`\n' "$BUILD_DIR"
    printf -- '- 总体结论：**%s**\n\n' "$([ "$OVERALL_EXIT" -eq 0 ] && echo "全部通过" || echo "存在失败")"
    printf '## 四级验证汇总\n\n'
    printf '| 级别 | 套件 | 状态 |\n|---|---|---|\n'
    printf '| L1 / L2 | C++ 单元测试 (`ctest -L unit`) | %s |\n' "$L12_STATUS"
    printf '| L3 | C++ 故障注入 (`ctest -L L3`) | %s |\n' "$L3_STATUS"
    printf '| L4 | 端到端全链路 (`ctest -L L4`) | %s |\n' "$L4_STATUS"
    printf '| L1–L4 | Python 全量 (`unittest discover`) | %s |\n\n' "$PY_STATUS"

    printf '## T01–T11 + COMBO 故障注入矩阵\n\n'
    printf '| 场景 | L3（C++ 链路） | L4（端到端 Python） |\n|---|---|---|\n'
    printf '| T01 正常采集 | %s | %s |\n' "$(scenario_l3_state T01)" "$(scenario_l4_state test_l4_t01_normal_acquisition)"
    printf '| T02 随机延迟 | %s | %s |\n' "$(scenario_l3_state T02)" "$(scenario_l4_state test_l4_t02_random_delay_jitter)"
    printf '| T03 乱序重排 | %s | %s |\n' "$(scenario_l3_state T03)" "$(scenario_l4_state test_l4_t03_out_of_order_matches_t01)"
    printf '| T04 随机丢包 | %s | %s |\n' "$(scenario_l3_state T04)" "$(scenario_l4_state test_l4_t04_random_packet_drop)"
    printf '| T05 连续中断 | %s | %s |\n' "$(scenario_l3_state T05)" "$(scenario_l4_state test_l4_t05_contiguous_outage_hard_cut)"
    printf '| T06 重复数据 | %s | %s |\n' "$(scenario_l3_state T06)" "$(scenario_l4_state test_l4_t06_duplicate_dedup_matches_t01)"
    printf '| T07 固定偏移 | %s | %s |\n' "$(scenario_l3_state T07)" "$(scenario_l4_state test_l4_t07_fixed_clock_offset)"
    printf '| T08 时钟漂移 | %s | %s |\n' "$(scenario_l3_state T08)" "$(scenario_l4_state test_l4_t08_clock_drift_calibration)"
    printf '| T09 数值尖峰 | %s | %s |\n' "$(scenario_l3_state T09)" "$(scenario_l4_state test_l4_t09_value_spikes_vs_real_step)"
    printf '| T10 多频重采样 | %s | %s |\n' "$(scenario_l3_state T10)" "$(scenario_l4_state test_l4_t10_multi_rate_resampling_and_unique_source)"
    printf '| T11 多路不同步 | %s | %s |\n' "$(scenario_l3_state T11)" "$(scenario_l4_state test_l4_t11_multi_stream_desync_rejected)"
    printf '| COMBO 组合故障 | %s | %s |\n' "$(scenario_l3_state COMBO)" "$(scenario_l4_state test_l4_combo_multi_fault_end_to_end)"
} > "$REPORT_FILE"

echo "Validation report written to: $REPORT_FILE"
exit "$OVERALL_EXIT"
