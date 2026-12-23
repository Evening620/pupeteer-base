"""Paired problem-level inference. Average repeated seeds before resampling."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .data import read


def interval(d):
    x = np.asarray(d, dtype=float)
    if len(x) < 2:
        return {"mean": float(x.mean()), "ci95": None}
    rng = np.random.default_rng(2025)
    means = [rng.choice(x, size=(100, len(x))).mean(1) for _ in range(20)]
    return {
        "mean": float(x.mean()),
        "ci95": np.quantile(np.concatenate(means), [0.025, 0.975]).tolist(),
    }


def compare(left, right, keys):
    def index(rows):
        d = defaultdict(dict)
        for r in rows:
            if r["seed"] in d[r["id"]]:
                raise ValueError("Repeated seed/problem")
            d[r["id"]][r["seed"]] = r
        return d

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys() or any(a[q].keys() != b[q].keys() for q in a):
        raise ValueError("Need the same non-empty questions and seeds")
    result = {"n": len(a)}
    for k in keys:
        xy = [
            (mean(r[k] for r in a[q].values()), mean(r[k] for r in b[q].values()))
            for q in sorted(a)
        ]
        result[k] = dict(
            left=mean(x for x, y in xy),
            right=mean(y for x, y in xy),
            **interval([x - y for x, y in xy]),
        )
        if k == "ok":
            result["wins_ties_losses"] = [
                sum(x > y for x, y in xy),
                sum(x == y for x, y in xy),
                sum(x < y for x, y in xy),
            ]
    return result


def summarize(rows, keys):
    return {k: mean(r[k] for r in rows) for k in keys}


EVAL = (
    "ok",
    "tokens",
    "calls",
    "routes",
    "encoder_tokens",
    "reward",
    "missing",
    "stopped",
    "truncated",
    "hit",
    "aborted",
    "fail_seen",
    "false_alarm",
    "recovered",
    "spoiled",
    "repeated",
)
SAMPLING = (
    "agent_tokens",
    "prompt",
    "completion",
    "calls",
    "encoder_tokens",
    "leaves",
    "reuse",
    "routes",
    "unique_routes",
    "unique_answers",
    "all_wrong",
    "sample_acc",
    "reward_std",
    "nonzero",
    "sign_flip",
    "forks",
    "mixed_forks",
    "entropy",
)


def across(paths_a, paths_b, split, mode_a, mode_b):
    def load(paths, mode):
        records = []
        for path in paths:
            selected = [r for r in read(Path(path) / f"{split}.jsonl") if r["mode"] == mode]
            if not selected:
                raise ValueError(f"No {mode} rows for {path}/{split}. Check bank and eval flags.")
            records.extend(selected)
        return records

    left, right = load(paths_a, mode_a), load(paths_b, mode_b)
    if len({r["protocol"] for r in left + right}) != 1:
        raise ValueError("Mismatched experiment settings")
    print(json.dumps(compare(left, right, EVAL), indent=2))
