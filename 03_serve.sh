#!/usr/bin/env bash
# Independent second service pair. May share read-only model weights with 01_serve.sh.
set -eo pipefail
cd "$(dirname "$0")"
export PILOT_GPUS="${PILOT_GPUS:-1}" PUPPETEER_ALIGNED=1
exec bash 01_serve.sh "$@"
