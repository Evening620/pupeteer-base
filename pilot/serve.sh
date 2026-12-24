#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${VLLM_VENV:-}" ]]; then
    source "$VLLM_VENV/bin/activate" >&2
    engine="$VLLM_VENV/bin/vllm"
    export VLLM_PYTHON="$VLLM_VENV/bin/python"
    if [[ ! -x "$engine" || ! -x "$VLLM_PYTHON" || ! "${VIRTUAL_ENV:-}" -ef "$VLLM_VENV" ]]; then
        echo "vLLM 虚拟环境激活失败，请检查 $VLLM_VENV/bin/activate、python 和 vllm。" >&2
        exit 2
    fi
    echo "[推理] $VLLM_PYTHON  $engine" >&2
elif [[ -n "${VLLM_BIN:-}" ]]; then
    engine="$VLLM_BIN"
elif [[ -x "$PWD/.vllm-venv/bin/vllm" ]]; then
    engine="$PWD/.vllm-venv/bin/vllm"
else
    engine=vllm
fi
if ! command -v "$engine" >/dev/null 2>&1; then
    echo "找不到 vLLM 命令 ${engine}。请激活装有 vLLM 的环境，或设置 VLLM_BIN=/绝对路径/bin/vllm。" >&2
    echo "尚未安装时，按 pilot/README.md 第 1 节创建 .vllm-venv。无需重装 .pilot-venv。" >&2
    exit 127
fi
if [[ "$1" == "--check" ]]; then
    command -v "$engine"
    exit 0
fi
if [[ "$1" == --env || "$1" == --prepare-skywork ]]; then
    py="${VLLM_PYTHON:-$(dirname "$(command -v "$engine")")/python}"
    if [[ "$1" == --env ]]; then
        exec "$py" -c 'import sys,torch,safetensors,transformers; from importlib.metadata import version; print("推理 Python",sys.executable,"vLLM",version("vllm"))'
    fi
    shift
    exec "$py" -m pilot.skywork_model "$@"
fi
model_dir="${MODEL_DIR:-$PWD/models}"
if [[ "$1" == embed && -n "${SKYWORK_BACKBONE:-}" ]]; then
    shift
    exec "$engine" serve "$SKYWORK_BACKBONE" --served-model-name "${EMBED_MODEL:?}" \
      --host 127.0.0.1 --port "${SERVE_PORT:-8101}" --max-model-len "${CONTEXT:-10240}" \
      --runner pooling --convert embed --pooler-config '{"pooling_type":"LAST","normalize":false}' \
      --load-format safetensors "$@"
fi
case "$1" in
    agent) name=Qwen3-4B-Instruct-2507; port=8000; opts=() ;;
    embed) name=Qwen3-Embedding-8B; port=8001; opts=(--runner pooling) ;;
    *) echo "usage: bash pilot/serve.sh agent|embed [extra vLLM arguments]" >&2; exit 2 ;;
esac
shift
exec "$engine" serve "$model_dir/$name" --served-model-name "Qwen/$name" \
  --host 127.0.0.1 --port "${SERVE_PORT:-$port}" --max-model-len "${CONTEXT:-16384}" "${opts[@]}" "$@"
