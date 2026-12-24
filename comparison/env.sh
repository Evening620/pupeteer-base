# Sourced from the repository root. Reuse the previous AutoDL layout when present.
export MODEL_DIR="${MODEL_DIR:-$PWD/models}"
export SKYWORK_DIR="${SKYWORK_DIR:-$MODEL_DIR/skywork-Reward-Qwen3-8B}"
if [[ -z "${VLLM_VENV:-}" && ! -x "$PWD/.vllm-venv/bin/vllm" && -x /root/autodl-tmp/pupeteer-base/.vllm-venv/bin/vllm ]]; then
    VLLM_VENV=/root/autodl-tmp/pupeteer-base/.vllm-venv
fi
export VLLM_VENV="${VLLM_VENV:-$PWD/.vllm-venv}"
export CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"

comparison_python() {
    unset PYTHONHOME PYTHONPATH
    if [[ -n "${EXP_PYTHON:-}" ]]; then
        :
    elif [[ -x "$PWD/.comparison-venv/bin/python" ]]; then
        EXP_PYTHON="$PWD/.comparison-venv/bin/python"
    elif [[ -r "$CONDA_BASE/etc/profile.d/conda.sh" ]] &&
         "$CONDA_BASE/bin/python" -c 'import torch,math_verify,modelscope' >/dev/null 2>&1; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
        conda activate base
        EXP_PYTHON="$CONDA_BASE/bin/python"
    else
        EXP_PYTHON="$PWD/.comparison-venv/bin/python"
    fi
    export EXP_PYTHON PATH="$(dirname "$EXP_PYTHON"):$PATH"
    export PYTHONPATH="$PWD/.comparison-tools"
}
