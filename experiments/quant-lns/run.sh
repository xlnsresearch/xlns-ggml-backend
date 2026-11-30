#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
lock_experiment quant-lns

setup_build
lib_run "$HERE/download.sh"

lib_run python3 "$HERE/run.py" "$@"

for d in "$HERE"/results/*/; do
    if [ -f "$d/runs.jsonl" ]; then
        write_report "$HERE/report.py" "$d" "$d/REPORT.md"
    fi
done
write_report "$HERE/report.py" --summary "$HERE/results" "$HERE/results/SUMMARY.md"
finish_work "$REPO_ROOT/build/exp-quant"
if [ "${CLEAN_MODELS:-0}" = 1 ]; then
    rm -f -- "$MODELS_DIR"/SmolLM2-135M-Instruct-{F16,Q8_0,Q4_K_M}.gguf "$MODELS_DIR"/Qwen2.5-0.5B-Instruct-{F16,Q8_0,Q4_K_M}.gguf
    echo "==> CLEAN_MODELS=1: removed the downloaded and quantized models"
fi
