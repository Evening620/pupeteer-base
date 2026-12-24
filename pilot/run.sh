#!/usr/bin/env bash
# One seed. Only test and quick-test access the held-out benchmarks.
set -eo pipefail
cd "$(dirname "$0")/.."
action=$1
SECONDS=0
root=${2:?specify run directory}
host=${3:-}
quick=0
testing=0
mock=()
case "$action" in
    smoke) mock=(--mock) ;;
    dev) ;;
    test) testing=1 ;;
    quick) quick=1 ;;
    quick-smoke) quick=1; mock=(--mock) ;;
    quick-test) quick=1; testing=1 ;;
    *) echo 'usage: bash pilot/run.sh smoke|dev|test|quick|quick-smoke|quick-test runs/NAME [a|b]' >&2; exit 2 ;;
esac

serial=0
if [[ "$host" == serial ]]; then
    ((quick)) || { echo "Use serial with quick, quick-test or quick-smoke" >&2; exit 2; }
    serial=1
    host=""
    export SHARED=1
fi
if [[ -n "$host" ]]; then
    if [[ "$quick" != 1 || ( "$host" != a && "$host" != b ) || "${SHARED:-0}" == 1 ]]; then
        echo "Use quick, quick-smoke or quick-test with host a or b and SHARED unset." >&2
        exit 2
    fi
    if ((testing)) && [[ ! -f "$root/dev-$host.json" ]]; then
        echo "Expected $root/dev-$host.json from the same host's quick run." >&2
        exit 2
    fi
fi
if ((quick)); then
    : "${TRAIN_N:=32}" "${VAL_N:=32}" "${DEV_N:=24}" "${PROBE_N:=8}" "${TOP:=1}" "${WORKERS:=2}"
    if [[ "$action" != quick-smoke && "${SHARED:-0}" != 1 ]]; then
        if [[ -n "$host" ]]; then
            python -m pilot.dual check-one
        else
            python -m pilot.dual check
        fi
    fi
fi
args=(--seed "${SEED:-7}" --depth "${DEPTH:-5}" --width "${WIDTH:-4}" --max-tokens "${MAX_TOKENS:-1536}"
      --budget "${BUDGET:-0}" --workers "${WORKERS:-1}" --top "${TOP:-2}" "${mock[@]}")
python -c 'from scipy.stats import t; from pilot.data import grade; import torch; assert grade("0.5", r"\frac{1}{2}"), "Math-Verify failed the fraction check"'
if ((testing)); then
    splits=(math500 aime25)
else
    splits=(dev)
    mkdir -p "$(dirname "$root")"
    mkdir "$root"
fi

run_method() {
    local method=$1 d="$root/$1" split
    local extra=()
    if [[ "$method" = tree || "$method" = flat ]]; then extra+=(--memory); fi
    if [[ "$method" = tree ]]; then extra+=(--single --by-type); fi
    if ((!testing)); then
        python -m pilot train "$d" --method "$method" -n "${TRAIN_N:-32}" "${args[@]}"
        if [[ "$method" = tree || "$method" = flat ]]; then
            python -m pilot validate "$d" -n "${VAL_N:-32}" --min-pairs "${MIN_PAIRS:-20}"
        fi
        if [[ "$method" = tree ]]; then
            python -m pilot probe "$d" -n "${PROBE_N:-16}" > "$root/probe.log"
        fi
    fi
    for split in "${splits[@]}"; do
        if [[ "$split" == dev ]]; then
            python -m pilot eval "$d" --split dev -n "${DEV_N:-32}" "${extra[@]}" > "$root/$method-dev.log"
        else
            python -m pilot eval "$d" --split "$split" "${extra[@]}"
        fi
    done
}

run_lane() {
    local lane=$1
    shift
    if [[ "${SHARED:-0}" != 1 ]]; then
        read -r EMBED_URL AGENT_URL <<< "$(python -m pilot.dual urls "$lane")"
        export EMBED_URL AGENT_URL
    fi
    # Only the vLLM services need CUDA. Keep PyTorch's small MLP on CPU.
    export CUDA_VISIBLE_DEVICES=""
    echo "lane $lane: $*  agent=${AGENT_URL:-default}  embed=${EMBED_URL:-default}"
    for m in "$@"; do
        local start=$SECONDS
        run_method "$m"
        echo "$m finished in $((SECONDS-start)) seconds"
    done
}

if ((serial)); then
    run_lane 0 flat tree_leaf tree puppeteer 2>&1 | tee "$root/$action-serial.log"
elif [[ -n "$host" ]]; then
    # Both rentals use the first local endpoint pair. Neither contacts the other.
    if [[ "$host" == a ]]; then methods=(flat tree_leaf); else methods=(tree puppeteer); fi
    run_lane 0 "${methods[@]}" 2>&1 | tee "$root/$action-$host.log"
    for split in "${splits[@]}"; do
        python -m pilot.merge export "$root" "$host" "$split"
    done
    echo "$SECONDS" > "$root/$action-$host-seconds.txt"
    exit 0
elif ((quick)); then
    echo "Parallel logs in $root/lane{0,1}-$action.log"
    run_lane 0 flat tree_leaf > "$root/lane0-$action.log" 2>&1 &
    first=$!
    run_lane 1 tree puppeteer > "$root/lane1-$action.log" 2>&1 &
    second=$!
    failed=0
    wait "$first" || { tail -20 "$root/lane0-$action.log" >&2; failed=1; }
    wait "$second" || { tail -20 "$root/lane1-$action.log" >&2; failed=1; }
    if ((failed)); then exit 1; fi
else
    for m in puppeteer flat tree_leaf tree; do run_method "$m"; done
fi
for split in "${splits[@]}"; do
    python -m pilot compare --left "$root/tree" --right "$root/flat" --split "$split" > "$root/$split-tree-v-flat.json"
    python -m pilot compare --left "$root/tree" --right "$root/tree_leaf" --split "$split" > "$root/$split-credit.json"
    if ((quick)); then
        python -m pilot compare --left "$root/tree" --right "$root/puppeteer" --split "$split" > "$root/$split-tree-v-puppeteer.json"
    fi
done
echo "$SECONDS" > "$root/$action-seconds.txt"
echo "Results saved in $root ($SECONDS seconds)"
