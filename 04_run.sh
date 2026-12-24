#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source comparison/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PUPPETEER_ALIGNED=1
comparison_python
if [[ "${1:-}" == status ]]; then
    shift
    if [[ "${1:-}" == --web ]]; then set -- runs/aligned-web-full-7; fi
    exec "$EXP_PYTHON" -m comparison.status "${1:-runs/aligned-full-7}"
fi
mkdir -p logs
log="logs/aligned-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "[实验] $EXP_PYTHON  日志 $log"
"$EXP_PYTHON" -m aligned "$@" 2>&1 | tee -a "$log"
