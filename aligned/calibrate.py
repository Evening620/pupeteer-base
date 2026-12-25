"""Fit frozen width thresholds from the 30 AIME24 training logs only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import quantiles
from zipfile import ZipFile


def calibrate(read):
    expected = {
        f"aime24-{part}-{number:02d}" for part in ("I", "II") for number in range(1, 16)
    }
    values = []
    for i in range(30):
        row = read(f"tree_grpo/train/{i:03d}.json")
        if row["id"] not in expected or not row["decisions"]:
            raise ValueError("Expected one training record for each AIME24 question")
        expected.remove(row["id"])
        for node in row["decisions"]:
            h = node["entropy"]
            if not math.isfinite(h) or not 0 <= h <= 1 or node["legal_count"] != 11:
                raise ValueError("Expected normalized entropy from the offline pool")
            values.append(h)
    low, high = quantiles(values, n=3, method="inclusive")
    if not 0 < low < high < 1:
        raise ValueError("Training distribution cannot separate three widths")
    return {
        "split": "aime24",
        "questions": 30,
        "nodes": len(values),
        "estimator": "all decision nodes, linear 1/3 and 2/3 quantiles",
        "entropy_sha256": hashlib.sha256(json.dumps(values).encode()).hexdigest(),
        "low": low,
        "high": high,
        "target_counts": [
            sum(h < low for h in values),
            sum(low <= h < high for h in values),
            sum(h >= high for h in values),
        ],
    }


def from_run(path):
    if path.is_dir():
        result = calibrate(lambda name: json.loads((path / name).read_text()))
        run = path.name
    else:
        with ZipFile(path) as z:
            suffix = "tree_grpo/train/000.json"
            prefixes = [n[: -len(suffix)] for n in z.namelist() if n.endswith(suffix)]
            if len(prefixes) != 1:
                raise ValueError("Expected one Tree-GRPO training run")
            result = calibrate(lambda name: json.loads(z.read(prefixes[0] + name)))
            run = Path(prefixes[0]).name
    return {"run": run, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(from_run(parser.parse_args().source), indent=2))
