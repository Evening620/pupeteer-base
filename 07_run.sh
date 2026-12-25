#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source comparison/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PUPPETEER_ALIGNED=1
unset PUPPETEER_BUDGET
comparison_python
if [[ "${1:-}" == status ]]; then
    exec "$EXP_PYTHON" -m comparison.status "${2:-runs/v4-tree-h0.8-0.9-full-7}"
fi
mkdir -p logs
log="logs/v4-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "[V4] $EXP_PYTHON  日志 $log"
"$EXP_PYTHON" -m v4 "$@" 2>&1 | tee -a "$log"
