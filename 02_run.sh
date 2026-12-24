#!/usr/bin/env bash
# This terminal never starts/stops vLLM. Legacy quick/test modes remain available.
set -eo pipefail
cd "$(dirname "$0")"
[[ -f pilot/run.sh ]] || { echo "请把两个脚本放在 Skywork-Pilot 目录，与 pilot/ 同级。" >&2; exit 2; }
if [[ -r comparison/env.sh && "${1:-full}" != quick && "${1:-full}" != test ]]; then
    source comparison/env.sh
    comparison_python
    export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
    [[ -x "$EXP_PYTHON" ]] || { echo "请先运行 bash 00_setup.sh" >&2; exit 2; }
    mkdir -p logs
    log="logs/compare-$(date +%Y%m%d-%H%M%S)-$$.log"
    echo "[实验] $EXP_PYTHON  日志 $log"
    exec > >(tee -a "$log") 2>&1
    exec "$EXP_PYTHON" -m comparison "$@"
fi
mode="${1:-quick}"
run="${2:-runs/sky7}"
case "$mode" in
    quick) action=quick ;;
    test) action=quick-test ;;
    *) echo "用法：bash 02_run.sh [quick|test] [runs/sky7]" >&2; exit 2 ;;
esac
mkdir -p logs
log="logs/experiment-$mode-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "实验日志 $PWD/$log"
exec > >(tee -a "$log") 2>&1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV VIRTUAL_ENV_PROMPT
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate base
export PATH="$CONDA_PREFIX/bin:$PATH"
echo "[实验] conda $CONDA_DEFAULT_ENV  $(command -v python)"
export AGENT_MODEL=Qwen/Qwen3-4B-Instruct-2507 EMBED_MODEL=Skywork/Skywork-Reward-V2-Qwen3-8B
export AGENT_URL=http://127.0.0.1:8100/v1 EMBED_URL=http://127.0.0.1:8101/v1 EMBED_DIM=4096
export SEED="${SEED:-7}"
if [[ ! -e pilot/data && ! -L pilot/data && -d ../pilot/data ]]; then
    ln -s "$PWD/../pilot/data" pilot/data
fi
# Freeze the server's verification record for this run, even if it stops later.
receipt="$(mktemp logs/skywork-client.XXXXXXXX)"
trap 'rm -f -- "$receipt"' EXIT
python - "$mode" "$run" "$receipt" <<'PY'
import json
import os
import sys
from pathlib import Path
from pilot import dual
from pilot.runtime import SKYWORK
mode, folder, receipt = sys.argv[1:]
run = Path(folder)
marker = Path("logs/skywork-ready.json")
try:
    meta = json.loads(marker.read_text())
    os.kill(meta["pid"], 0)
except (OSError, KeyError, ValueError):
    sys.exit("服务尚未就绪，请先在终端一运行 bash 01_serve.sh，等到 SKYWORK READY。")
if meta["encoder"] != SKYWORK or meta["agent"] != os.environ["AGENT_MODEL"] or meta["endpoints"] != dual.endpoints(0):
    sys.exit("服务配置与 Skywork 实验不匹配。")
for kind in ("AGENT", "EMBED"):
    url = os.environ[kind + "_URL"]
    if not dual.ready(url, os.environ[kind + "_MODEL"]):
        sys.exit(f"无法连接预期模型 {url}，请检查终端一。")
if mode == "quick":
    if run.exists():
        sys.exit(f"{run} 已存在，请使用新目录，例如 bash 02_run.sh quick runs/sky7_2")
    splits = ("train", "validate", "dev")
else:
    splits = ("math500", "aime25")
    for method in ("flat","tree_leaf","tree","puppeteer"):
        d = run / method
        if not all((d/f).is_file() for f in ("dev.json","router.pt","config.json")):
            sys.exit(f"缺少已完成的开发实验 {d}")
        saved = json.loads((d/"config.json").read_text())
        if saved["mock"] or saved["encoder"] != SKYWORK or saved["agent"] != meta["agent"]:
            sys.exit(f"训练模型与当前服务不匹配 {d}")
        if any((d/f"{s}.jsonl").exists() for s in splits):
            sys.exit(f"{d} 已有测试输出，未覆盖。")
for split in splits:
    if not Path(f"pilot/data/{split}.jsonl").is_file():
        sys.exit(f"找不到 pilot/data/{split}.jsonl，请检查原项目数据。")
Path(receipt).write_text(json.dumps(meta, indent=2)+"\n")
print("[实验] 两个服务均已就绪，原模型向量校验", "通过" if meta["verified"] else "已跳过")
PY
echo "[实验] $mode  $run  Flat → Tree-Leaf → Tree → Puppeteer"
bash pilot/run.sh "$action" "$run" serial
cp "$receipt" "$run/$action-skywork.json"
echo "[实验] 完成。服务仍在终端一运行。"
