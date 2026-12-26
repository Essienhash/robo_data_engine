#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-tests}"
BUILD_JOBS="${BUILD_JOBS:-2}"

DATASET_DIR="$ROOT_DIR/tests/fixtures/lerobot_mini"
POLICY="balanced"
MIN_EP_RATIO="0.50"
MIN_FRAME_RATIO="0.50"
PRESET="6dof"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mini)
            DATASET_DIR="$ROOT_DIR/tests/fixtures/lerobot_mini"
            PRESET="6dof"
            shift
            ;;
        --dataset)
            DATASET_DIR="$2"
            PRESET="none"
            shift 2
            ;;
        --policy)
            POLICY="$2"
            shift 2
            ;;
        --min-usable-episode-ratio)
            MIN_EP_RATIO="$2"
            shift 2
            ;;
        --min-usable-frame-ratio)
            MIN_FRAME_RATIO="$2"
            shift 2
            ;;
        --preset)
            PRESET="$2"
            shift 2
            ;;
        --use-default-6dof-limits)
            PRESET="6dof"
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--mini | --dataset <path/to/lerobot_dataset>] [--policy balanced|strict] [--preset none|6dof|pusht]

Examples:
  $0 --mini
  $0 --mini --policy strict
  $0 --dataset data/lerobot/pusht --preset pusht --policy balanced
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "$DATASET_DIR" ]]; then
    echo "Error: LeRobot dataset directory not found: $DATASET_DIR" >&2
    exit 1
fi

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DBUILD_TESTING=ON -DROBO_REQUIRE_PYTHON_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target lerobot_eval --parallel "$BUILD_JOBS"

DS_NAME="$(basename "$DATASET_DIR")"
STAMP="$(date '+%Y%m%d-%H%M%S')"
OUT_DIR="$ROOT_DIR/test-reports/lerobot-${DS_NAME}-${STAMP}"
mkdir -p "$OUT_DIR"

echo "=== Running LeRobot v2.0/v2.1 Audit on $DATASET_DIR (policy=$POLICY, preset=$PRESET) ==="
PYTHON_EXE="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_EXE" ]]; then
    if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
        PYTHON_EXE="$ROOT_DIR/.venv/bin/python"
    else
        PYTHON_EXE="python3"
    fi
fi

PYTHONPATH="$ROOT_DIR" "$PYTHON_EXE" -c "import sys; from python.qa_pipeline.lerobot_audit import _cli; raise SystemExit(_cli())" \
    --dataset "$DATASET_DIR" \
    --out-manifest "$OUT_DIR/audit_manifest.json" \
    --out-report "$OUT_DIR/report.md" \
    --policy "$POLICY" \
    --preset "$PRESET" \
    --min-usable-episode-ratio "$MIN_EP_RATIO" \
    --min-usable-frame-ratio "$MIN_FRAME_RATIO" \
    --cpp-eval "$BUILD_DIR/lerobot_eval"

echo "LeRobot audit artifacts generated in: $OUT_DIR"
