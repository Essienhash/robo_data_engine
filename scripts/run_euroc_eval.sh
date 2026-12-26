#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-tests}"
BUILD_JOBS="${BUILD_JOBS:-2}"

MAV0_DIR="$ROOT_DIR/tests/fixtures/euroc_mini/mav0"
SEQ_NAME="euroc_mini"
IMAGE_STRIDE=10
MAX_IMAGES=100
SYNC_TOL_MS=10
MAX_GAP_MS=25
BENCH_RUNS=5

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mini)
            MAV0_DIR="$ROOT_DIR/tests/fixtures/euroc_mini/mav0"
            SEQ_NAME="euroc_mini"
            shift
            ;;
        --mav0)
            MAV0_DIR="$2"
            SEQ_NAME="$(basename "$(dirname "$MAV0_DIR")")"
            shift 2
            ;;
        --sequence)
            SEQ_NAME="$2"
            shift 2
            ;;
        --image-stride)
            IMAGE_STRIDE="$2"
            shift 2
            ;;
        --max-images)
            MAX_IMAGES="$2"
            shift 2
            ;;
        --sync-tol-ms)
            SYNC_TOL_MS="$2"
            shift 2
            ;;
        --max-gap-ms)
            MAX_GAP_MS="$2"
            shift 2
            ;;
        --bench-runs)
            BENCH_RUNS="$2"
            shift 2
            ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--mini | --mav0 <path/to/mav0>] [--sequence NAME] [--image-stride N] [--max-images N]

Examples:
  $0 --mini
  $0 --mav0 data/euroc/MH_01_easy/mav0 --sequence MH_01_easy --image-stride 10 --max-images 100

Official EuRoC MAV download (ASL format):
  mkdir -p data/euroc/MH_01_easy && cd data/euroc/MH_01_easy
  curl -LO http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_01_easy/MH_01_easy.zip
  unzip MH_01_easy.zip
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "$MAV0_DIR" ]]; then
    echo "Error: mav0 directory not found: $MAV0_DIR" >&2
    exit 1
fi

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DBUILD_TESTING=ON -DROBO_REQUIRE_PYTHON_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --target euroc_eval --parallel "$BUILD_JOBS"

STAMP="$(date '+%Y%m%d-%H%M%S')"
OUT_DIR="$ROOT_DIR/test-reports/euroc-${SEQ_NAME}-${STAMP}"
mkdir -p "$OUT_DIR"

echo "=== [1/2] Running C++ euroc_eval on $MAV0_DIR ==="
"$BUILD_DIR/euroc_eval" \
    --mav0 "$MAV0_DIR" \
    --sequence "$SEQ_NAME" \
    --out-pipeline "$OUT_DIR/pipeline.json" \
    --out-metrics "$OUT_DIR/metrics.json" \
    --sync-tol-ms "$SYNC_TOL_MS" \
    --max-gap-ms "$MAX_GAP_MS" \
    --bench-runs "$BENCH_RUNS"

echo "=== [2/2] Running Python QA, sampled PNG audit & Markdown report ==="
PYTHONPATH="$ROOT_DIR" python3 -c "import sys; from python.qa_pipeline.euroc_eval_runner import _cli; raise SystemExit(_cli())" \
    --pipeline-json "$OUT_DIR/pipeline.json" \
    --metrics-json "$OUT_DIR/metrics.json" \
    --mav0 "$MAV0_DIR" \
    --out-report "$OUT_DIR/report.md" \
    --image-stride "$IMAGE_STRIDE" \
    --max-images "$MAX_IMAGES"

echo "EuRoC artifacts generated in: $OUT_DIR"
