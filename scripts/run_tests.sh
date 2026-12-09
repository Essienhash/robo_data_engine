#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-tests}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/test-reports}"
REPORT_FILE="${REPORT_FILE:-$REPORT_DIR/test-report-$(date '+%Y%m%d-%H%M%S').md}"
BUILD_JOBS="${BUILD_JOBS:-2}"

mkdir -p "$BUILD_DIR" "$REPORT_DIR" "$(dirname "$REPORT_FILE")"
RUN_AT="$(date '+%Y-%m-%d %H:%M:%S %Z')"
CONFIG_LOG="$BUILD_DIR/configure.log"
BUILD_LOG="$BUILD_DIR/build.log"
TEST_LOG="$BUILD_DIR/ctest.log"
STATUS="通过"
CTEST_EXIT=1

# Clear previous logs so a configure/build failure cannot leak stale test results into the report.
: > "$CONFIG_LOG"
: > "$BUILD_LOG"
: > "$TEST_LOG"

if ! cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DBUILD_TESTING=ON >"$CONFIG_LOG" 2>&1; then
    STATUS="失败（配置）"
    cat "$CONFIG_LOG"
elif ! cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS" >"$BUILD_LOG" 2>&1; then
    STATUS="失败（构建）"
    cat "$BUILD_LOG"
else
    if ctest --test-dir "$BUILD_DIR" --verbose --output-on-failure 2>&1 | tee "$TEST_LOG"; then
        CTEST_EXIT=0
    else
        CTEST_EXIT=${PIPESTATUS[0]}
        STATUS="失败（测试）"
    fi
fi

if [[ -s "$TEST_LOG" ]]; then
    TEST_SUMMARY="$(awk '/Checks:|Failures:|[0-9]+% tests passed|Total Test time/ { print }' "$TEST_LOG" | sed 's/|/\\|/g')"
    if [[ -z "$TEST_SUMMARY" ]]; then TEST_SUMMARY="测试日志中没有可汇总的执行结果。"; fi
else
    TEST_SUMMARY="测试未运行。"
fi

{
    printf '# 测试报告\n\n'
    printf -- '- 执行时间：%s\n' "$RUN_AT"
    printf -- '- 执行状态：%s\n' "$STATUS"
    printf -- '- 构建目录：`%s`\n' "$BUILD_DIR"
    printf -- '- 并行构建任务：%s\n' "$BUILD_JOBS"
    printf -- '- 测试框架：CTest（core / window / one_to_one）\n\n'
    printf '## 执行摘要\n\n```text\n%s\n```\n' "$TEST_SUMMARY"
    printf '\n## 详细日志\n\n- 配置：`%s`\n- 构建：`%s`\n- 测试：`%s`\n' "$CONFIG_LOG" "$BUILD_LOG" "$TEST_LOG"
} > "$REPORT_FILE"

printf '\n测试报告：%s\n' "$REPORT_FILE"
exit "$CTEST_EXIT"
