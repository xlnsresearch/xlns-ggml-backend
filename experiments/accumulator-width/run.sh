#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
lock_experiment accumulator-width

setup_build
ensure_models
export WIKITEXT_ZIP="${WIKITEXT_ZIP:-$MODELS_DIR/wikitext-2-raw-v1.zip}"
download "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" "$WIKITEXT_ZIP"

lib_run python3 "$HERE/run.py" -m "$MODEL_SMOLLM" -m "$MODEL_QWEN" "$@"

write_report "$HERE/report.py" "$HERE/results" "$HERE/results/REPORT.md"
finish_work "$REPO_ROOT/build/exp-acc"
