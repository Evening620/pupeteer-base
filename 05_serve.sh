#!/usr/bin/env bash
# Dedicated service. Never guess which GPU is available.
set -eo pipefail
cd "$(dirname "$0")"
if [[ ! "${PILOT_GPUS:-}" =~ ^[0-9]+$ ]]; then
    echo '请先用 nvidia-smi 查看空闲 GPU，再指定单卡，例如 PILOT_GPUS=0 bash 05_serve.sh' >&2
    exit 2
fi
busy=$(nvidia-smi -i "$PILOT_GPUS" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$busy" ]]; then
    echo "GPU $PILOT_GPUS 已有计算任务，未启动新服务。请换空闲卡或使用 06_run.sh full --after。" >&2
    exit 2
fi
export PUPPETEER_BUDGET=1
unset PUPPETEER_ALIGNED
exec bash 01_serve.sh "$@"
