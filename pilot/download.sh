#!/usr/bin/env bash
# Run under the Python environment with modelscope==1.40.3.
set -euo pipefail
cd "$(dirname "$0")/.."
target=$1
case "$target" in
    data|models|all) ;;
    *) echo "usage: bash pilot/download.sh data|models|all" >&2; exit 2 ;;
esac
if [[ "$target" != models ]]; then
    # Keep both files named test.jsonl in distinct directories.
    dest=pilot/ms
    modelscope download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset --local-dir "$dest/math500"
    modelscope download math-ai/aime25 test.jsonl --repo-type dataset --local-dir "$dest/aime25"
    modelscope download AI-ModelScope/MATH-lighteval data/train-00000-of-00001.parquet \
        --repo-type dataset --local-dir "$dest/math"
    python -m pilot prepare --modelscope
fi
if [[ "$target" != data ]]; then
    model_dir="${MODEL_DIR:-$PWD/models}"
    modelscope download Qwen/Qwen3-4B-Instruct-2507 --local-dir "$model_dir/Qwen3-4B-Instruct-2507"
    modelscope download Qwen/Qwen3-Embedding-8B --local-dir "$model_dir/Qwen3-Embedding-8B"
fi
