#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source comparison/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
unset PUPPETEER_ALIGNED PUPPETEER_BUDGET
comparison_python
if [[ "${1:-}" == status ]]; then
    shift
    exec "$EXP_PYTHON" -m comparison.status "${1:-runs/puppeteer-budget-full-7}"
fi
mkdir -p logs
log="logs/puppeteer-budget-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "[Puppeteer-Budget] $EXP_PYTHON  日志 $log"
"$EXP_PYTHON" -m budget "$@" 2>&1 | tee -a "$log"
