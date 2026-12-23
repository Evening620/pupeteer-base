#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
model_dir="${MODEL_DIR:-$PWD/models}"
case "$1" in
    agent) name=Qwen3-4B-Instruct-2507; port=8000; opts=() ;;
    embed) name=Qwen3-Embedding-8B; port=8001; opts=(--runner pooling) ;;
    *) echo "usage: bash pilot/serve.sh agent|embed [extra vLLM arguments]" >&2; exit 2 ;;
esac
shift
exec vllm serve "$model_dir/$name" --served-model-name "Qwen/$name" \
  --host 127.0.0.1 --port "${SERVE_PORT:-$port}" --max-model-len "${CONTEXT:-16384}" "${opts[@]}" "$@"
