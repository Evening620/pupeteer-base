"""Move only paired metrics between two independent rentals, never weights or transcripts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .data import BASE, read
from .report import EVAL, compare

METHODS = {"a": ("flat", "tree_leaf"), "b": ("tree", "puppeteer")}


def load(path):
    return json.loads(path.read_text())


def export(root, host, split):
    methods = {}
    settings = None
    for method in METHODS[host]:
        folder = root / method
        cfg = load(folder / "config.json")
        if cfg.pop("method") != method:
            raise ValueError(f"Unexpected method in {folder}")
        cfg.pop("run")
        if settings is not None and cfg != settings:
            raise ValueError("Inconsistent training settings")
        settings = cfg
        rows = read(folder / f"{split}.jsonl")
        scores = [
            {k: r[k] for k in ("seed", "id", "protocol", *EVAL)} for r in rows if r["mode"] == "off"
        ]
        evaluation = load(folder / f"{split}.json")
        if not scores or len(scores) != evaluation["n"]:
            raise ValueError(f"Incomplete evaluation in {folder}")
        item = {"scores": scores, "eval": evaluation, "training": load(folder / "training.json")}
        if method in ("flat", "tree"):
            item["validation"] = load(folder / "validation.json")
        if method == "tree" and split == "dev":
            item["probe"] = load(folder / "probe.json")
        methods[method] = item
    hashes = (
        {}
        if settings["mock"]
        else {
            s: sha256((BASE / "data" / f"{s}.jsonl").read_bytes()).hexdigest()
            for s in ("train", "validate", split)
        }
    )
    result = {
        "host": host,
        "split": split,
        "settings": settings,
        "hashes": hashes,
        "methods": methods,
    }
    path = root / f"{split}-{host}.json"
    path.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(f"Report for host {host}: {path}")


def merge(a, b):
    if (a["host"], b["host"]) != ("a", "b"):
        raise ValueError("Pass the report from host a first, then host b")
    for key in ("split", "settings", "hashes"):
        if a[key] != b[key]:
            raise ValueError(f"Reports differ in {key}. Use matched runs.")
    methods = a["methods"] | b["methods"]
    if len({r["protocol"] for m in methods.values() for r in m["scores"]}) != 1:
        raise ValueError("Mismatched evaluation protocol")
    result = {"split": a["split"], "settings": a["settings"]}
    for name, other in (
        ("tree-v-flat", "flat"),
        ("credit", "tree_leaf"),
        ("tree-v-puppeteer", "puppeteer"),
    ):
        result[name] = compare(methods["tree"]["scores"], methods[other]["scores"], EVAL)
    result["summaries"] = {
        m: {k: v for k, v in item.items() if k != "scores"} for m, item in methods.items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("root", type=Path)
    ex.add_argument("host", choices=METHODS)
    ex.add_argument("split", choices=("dev", "math500", "aime25"))
    comp = sub.add_parser("compare")
    comp.add_argument("a", type=Path)
    comp.add_argument("b", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.root, args.host, args.split)
    else:
        print(json.dumps(merge(load(args.a), load(args.b)), indent=2, allow_nan=False))
