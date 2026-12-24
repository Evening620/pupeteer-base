#!/usr/bin/env bash
# The experiment and all pilot/run.sh children use Conda base.
# Only pilot/serve.sh subprocesses activate the vLLM virtualenv.
set -eo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
if [[ "$(basename "$PWD")" == Skywork-Pilot ]]; then
    base="$(dirname "$PWD")"
fi
unset PYTHONPATH PYTHONHOME
export MODEL_DIR="${MODEL_DIR:-$base/models}"
export SKYWORK_DIR="${SKYWORK_DIR:-$MODEL_DIR/skywork-Reward-Qwen3-8B}"
export VLLM_VENV="${VLLM_VENV:-$base/.vllm-venv}"
if [[ ! -r "$VLLM_VENV/bin/activate" ]]; then
    echo "找不到 $VLLM_VENV/bin/activate。请设置 VLLM_VENV 为原来 source 命令中 /bin/activate 之前的绝对路径。" >&2
    exit 2
fi
VLLM_VENV="$(cd "$VLLM_VENV" && pwd)"
unset VLLM_BIN VLLM_PYTHON

if [[ -z "${CONDA_BASE:-}" ]]; then
    if [[ -x "${CONDA_EXE:-}" ]]; then
        CONDA_BASE="$("$CONDA_EXE" info --base)"
    elif command -v conda >/dev/null 2>&1; then
        CONDA_BASE="$(conda info --base)"
    else
        CONDA_BASE=/root/miniconda3
    fi
fi
if [[ ! -r "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
    echo "找不到 conda.sh。请设置 CONDA_BASE 为 Conda 安装目录，例如 /root/miniconda3。" >&2
    exit 2
fi
# Remove an inherited virtualenv from this script's PATH only.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PATH=":${PATH}:"
    PATH="${PATH//:${VIRTUAL_ENV}\/bin:/:}"
    PATH="${PATH#:}"
    export PATH="${PATH%:}"
    unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate base
export PATH="$CONDA_PREFIX/bin:$PATH"
echo "[实验] conda $CONDA_DEFAULT_ENV  $(command -v python)"
if [[ "${1:-}" == "--env" ]]; then
    python -c 'import sys,torch,scipy,math_verify; print("实验 Python", sys.executable)'
    exec bash pilot/serve.sh --env
fi
if [[ "$base" != "$PWD" && ! -e pilot/data && ! -L pilot/data && -d "$base/pilot/data" ]]; then
    ln -s "$base/pilot/data" pilot/data
fi
exec "$CONDA_PREFIX/bin/python" -m pilot.skywork "$@"
