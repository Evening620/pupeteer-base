#!/usr/bin/env bash
# Linux GPU server. "client" installs and tests just the CPU experiment environment.
set -eo pipefail
cd "$(dirname "$0")"
source comparison/env.sh
mode="${1:-all}"
case "$mode" in
    all|client|env|vllm) ;;
    *) echo "Usage: bash 00_setup.sh [all|client|env|vllm]" >&2; exit 2 ;;
esac
unset PYTHONHOME PYTHONPATH
bootstrap="${PYTHON:-$(command -v python3)}"
echo "[配置] $bootstrap  $("$bootstrap" -V)  vLLM 环境 $VLLM_VENV"

# Keep pip's configured mirror on the first attempt. Never change the global pip config.
install_packages() {
    local interpreter="$1" fallback="${PIP_FALLBACK_INDEX-https://pypi.org/simple}"
    shift
    if "$interpreter" -m pip install "$@"; then return 0; fi
    if [[ -z "$fallback" || "$fallback" == "${PIP_INDEX_URL:-}" ]]; then return 1; fi
    echo "[配置] 当前 pip 源安装失败，使用备用源重试，依赖版本不变。" >&2
    "$interpreter" -m pip install --index-url "$fallback" "$@"
}

# vllm-only is independent of the experiment grader and dataset downloads.
if [[ "$mode" != vllm ]]; then
    comparison_python
    if [[ "$EXP_PYTHON" == "$PWD/.comparison-venv/bin/python" ]]; then
        if [[ ! -x "$EXP_PYTHON" ]]; then "$bootstrap" -m venv .comparison-venv; fi
        "$EXP_PYTHON" -m pip install torch==2.8.0 --index-url "${CPU_INDEX:-https://download.pytorch.org/whl/cpu}"
        install_packages "$EXP_PYTHON" "modelscope==1.40.3" "numpy==1.26.4"
    fi
    echo "[实验] $EXP_PYTHON"
    "$EXP_PYTHON" -c 'import torch,modelscope; print(torch.__version__)'
    if ! "$EXP_PYTHON" -c 'from importlib.metadata import version; import pydantic_monty; assert version("pydantic-monty")=="0.0.18"' 2>/dev/null; then
        install_packages "$EXP_PYTHON" --upgrade --target "$PWD/.comparison-tools" --no-deps pydantic-monty==0.0.18
    fi
    if ! "$EXP_PYTHON" -c 'import pyarrow.parquet' 2>/dev/null; then
        install_packages "$EXP_PYTHON" --upgrade --target "$PWD/.comparison-tools" --no-deps pyarrow==18.1.0
    fi
    if ! "$EXP_PYTHON" -c 'import tenacity,yaml' 2>/dev/null; then
        install_packages "$EXP_PYTHON" --upgrade --target "$PWD/.comparison-tools" --no-deps tenacity==9.1.2 PyYAML==6.0.3
    fi
    if ! "$EXP_PYTHON" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then
        echo '新版工具需要 Python 3.11+，请先指定 EXP_PYTHON 为含 torch 和 modelscope 的 3.11/3.12 解释器。' >&2
        exit 2
    fi
    if ! "$EXP_PYTHON" -c 'from importlib.metadata import version; import wasi_python; assert version("wasi-python")=="0.1.8" and version("wasmtime")=="51.0.0"' 2>/dev/null; then
        install_packages "$EXP_PYTHON" --only-binary=:all: --upgrade --target "$PWD/.comparison-tools" wasi-python==0.1.8 wasmtime==51.0.0
    fi
    echo '[工具] 首次启动 Python 沙箱需本地编译并缓存，可能需要几十秒'
    "$EXP_PYTHON" -m aligned.tools
    "$EXP_PYTHON" -m comparison.data
    "$EXP_PYTHON" -m unittest -v comparison.test_comparison aligned.test_aligned budget.test_budget v4.test_v4
    if [[ "$mode" == client ]]; then exit 0; fi
fi
unset PYTHONPATH
if [[ ! -r "$VLLM_VENV/bin/activate" || ! -x "$VLLM_VENV/bin/vllm" ]]; then
    if [[ ! -x "$VLLM_VENV/bin/python" || ! -r "$VLLM_VENV/bin/activate" ]]; then "$bootstrap" -m venv "$VLLM_VENV"; fi
    install_packages "$VLLM_VENV/bin/python" --upgrade pip
    install_packages "$VLLM_VENV/bin/python" vllm==0.11.0 transformers==4.57.1 \
        --extra-index-url https://download.pytorch.org/whl/cu128
fi
"$VLLM_VENV/bin/python" - <<'PY'
from importlib.metadata import version
import torch, transformers, safetensors, vllm
print('vLLM',version('vllm'),'transformers',transformers.__version__,'GPU',torch.cuda.get_device_name(0))
if version('vllm').split('+')[0]!='0.11.0' or transformers.__version__.split('.')[0]!='4':
    raise SystemExit('Use VLLM_VENV pointing at a separate vLLM 0.11.0 + Transformers 4 environment.')
PY
if [[ "$mode" == env || "$mode" == vllm ]]; then exit 0; fi
"$EXP_PYTHON" - <<'PY'
import json,os,subprocess
from pathlib import Path
for repo,d in [('Skywork/Skywork-Reward-V2-Qwen3-8B',Path(os.environ['SKYWORK_DIR'])),
               ('Qwen/Qwen3-4B-Instruct-2507',Path(os.environ['MODEL_DIR'])/'Qwen3-4B-Instruct-2507')]:
    index=d/'model.safetensors.index.json'
    shards=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    if not all((d/f).is_file() for f in shards|{'config.json','tokenizer.json','tokenizer_config.json'}):
        print('Downloading missing model files',repo,d,flush=True)
        subprocess.run(['modelscope','download',repo,'--local-dir',str(d)],check=True)
    else:
        print('Using',d)
PY
echo '准备完成。终端一运行 bash 01_serve.sh，看到 SKYWORK READY 后在终端二运行 bash 02_run.sh full。'
