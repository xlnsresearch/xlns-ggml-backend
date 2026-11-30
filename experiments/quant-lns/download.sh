#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"

download "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf" \
    "$MODELS_DIR/SmolLM2-135M-Instruct-F16.gguf"
download "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf" \
    "$MODELS_DIR/Qwen2.5-0.5B-Instruct-F16.gguf"
echo "==> F16 models in $MODELS_DIR"
