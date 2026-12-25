"""Train V1.5 Stable with structural inputs on AIME24 and freeze on AIME25."""

import argparse
import fcntl
import hashlib
import json
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch

from aligned.__main__ import save, service
from aligned.agents import MODEL
from aligned.results import report
from aligned.rollout import routing_stats
from aligned.tools import TOOL_VERSIONS, check_runtime
from comparison.__main__ import summarize, write
from comparison.agents import ACTIONS
from comparison.data import datasets
from comparison.routing import csv_row, write_csv
from pilot.runtime import SKYWORK

from .agents import Backend
from .rollout import POOL, Config, run_question
from .router import FEATURES, OFFLINE, Router

METHOD = "tree_grpo"
THRESHOLDS = {"low": 0.8, "high": 0.9}


def manifest(mode, cfg, train, test, meta):
    files = [
        p
        for folder in (
            "v4",
            "aligned",
            "comparison",
            "budget",
            "puppeteer/inference/policy",
        )
        for p in Path(folder).glob("*.py")
        if not p.name.startswith("test_")
    ]
    files.extend(
        Path(f)
        for f in (
            "pilot/runtime.py",
            "pilot/data.py",
            "pilot/sampling.py",
            "puppeteer/personas/personas.jsonl",
            "puppeteer/tools/code_interpreter.py",
        )
    )
    return {
        "mode": mode,
        "methods": [METHOD],
        "config": asdict(cfg),
        "service": meta,
        "splits": {
            "train": [r["id"] for r in train],
            "aime25": [r["id"] for r in test],
        },
        "data_hash": hashlib.sha256(
            json.dumps(train + test, sort_keys=True).encode()
        ).hexdigest(),
        "sources": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)
        },
        "protocol": "v4-tree-fixed-entropy",
        "encoder": SKYWORK,
        "agent": MODEL,
        "temperature": Backend.temperature,
        "top_p": Backend.top_p,
        "actions": list(ACTIONS),
        "offline_actions": list(OFFLINE),
        "dynamic_mask": True,
        "features": list(FEATURES),
        "memory": False,
        "ranking_loss": False,
        "web": False,
        "tools": TOOL_VERSIONS,
        "torch_version": str(torch.__version__),
        "global_path_limit": None,
        "tree_grpo": {
            "algorithm": "hierarchical GRPO",
            "replacement": False,
            "ratio": "conditional",
            "thresholds": THRESHOLDS,
            "threshold_policy": "fixed thresholds for all nodes and splits",
        },
    }


def sensitivity(rows):
    """Compare distributions with identical masks. No extra inference."""
    roots, within = [], []
    for r in rows:
        roots.append(r["decisions"][0]["prob"])
        grouped = {}
        for d in r["decisions"]:
            key = (d["depth"], tuple(p > 0 for p in d["prob"]))
            grouped.setdefault(key, []).append(d["prob"])
        within.extend(pair for g in grouped.values() for pair in combinations(g, 2))

    def tv(pairs):
        distances = [
            sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2 for p, q in pairs
        ]
        return {
            "pairs": len(distances),
            "mean_tv": mean(distances) if distances else None,
        }

    return {
        "between_question_roots": tv(combinations(roots, 2)),
        "within_question_same_depth_mask": tv(within),
    }


def phase(folder, backend, cfg, rows, train):
    split = "train" if train else "aime25"
    logs = folder / split
    logs.mkdir(parents=True, exist_ok=True)
    net = Router(backend.dim, cfg.seed)
    checkpoint = folder / "checkpoint.pt"
    start, opt = 0, None
    if train:
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            start = saved["done"]
        elif any(logs.glob("*.json")) and (folder / "router.pt").exists():
            raise SystemExit(f"训练断点缺失 {checkpoint}，请恢复断点或使用新目录")
    else:
        net.load_state_dict(
            torch.load(folder / "router.pt", map_location="cpu", weights_only=True)
        )
        net.eval().requires_grad_(False)
    results, table = [], []
    for i, row in enumerate(rows):
        path = logs / f"{i:03d}.json"
        resumed = i < start if train else path.exists()
        if resumed:
            record = json.loads(path.read_text())
            if record["id"] != row["id"]:
                raise ValueError(f"题目不匹配 {path}")
        else:
            print(
                f"[开始] {METHOD} {split} {i + 1}/{len(rows)} {row['id']}", flush=True
            )
            begin = time.monotonic()
            record = run_question(net, opt, backend, row, METHOD, cfg, THRESHOLDS)
            record["seconds"] = time.monotonic() - begin
            write(path, record)
            if train:
                save(
                    checkpoint,
                    {
                        "done": i + 1,
                        "model": net.state_dict(),
                        "optimizer": opt.state_dict(),
                    },
                )
        results.append(record)
        window = routing_stats(results[-5:], POOL)
        item = csv_row(METHOD, split, i + 1, record, window)
        item.update(
            {
                k: record["usage"].get(k, 0)
                for k in (
                    "truncated",
                    "completion",
                    "prompt",
                    "encoder_tokens",
                    "tool_executions",
                    "tool_repairs",
                )
            }
        )
        item["unused_calls"] = record["unused_calls"]
        table.append(item)
        if not resumed or i + 1 == len(rows):
            write_csv(folder / f"{split}-routing.csv", table)
            print(
                f"{METHOD} {split} {i + 1}/{len(rows)} {row['id']} calls={item['calls']} "
                f"tokens={item['agent_tokens']} ok={item['ok']} H={item['mean_entropy']:.5f} "
                f"pmax={item['mean_pmax']:.5f} root_H={item['root_entropy']:.5f} "
                f"root_pmax={item['root_pmax']:.5f} top={item['dominant_agent']}({item['dominant_agent_share']:.1%}) "
                f"paths={item['unique_paths']}/{item['leaves']} truncated={item['truncated']} {record['seconds']:.1f}s",
                flush=True,
            )
    if train:
        save(folder / "router.pt", net.state_dict())
    summary = summarize(results)
    summary.update(
        routing=routing_stats(results, POOL),
        last5_routing=window,
        mean_leaves=mean(len(r["leaves"]) for r in results),
    )
    if not train:
        summary["sensitivity"] = sensitivity(results)
    write(folder / f"{split}.json", summary)
    return results


def experiment(run, mode, cfg):
    mock = mode == "mock"
    if mock:
        rows = [
            {"id": str(i), "problem": f"{i}+2", "answer": str(i + 2)} for i in range(8)
        ]
        train, test = rows[:6], rows[6:]
    else:
        train, test = datasets(cfg.data_seed)
        if mode == "smoke":
            train, test = train[:1], test[:1]
    _, meta = service(mock)
    backend = Backend(
        mock=mock, context=meta.get("context", 10240), max_tokens=cfg.max_tokens
    )
    config = manifest(mode, cfg, train, test, meta)
    path = run / "config.json"
    if (path.exists() and json.loads(path.read_text()) != config) or (
        not path.exists() and any(p.name != ".lock" for p in run.iterdir())
    ):
        raise SystemExit(f"{run} 与当前配置、代码或数据不一致，请通过 --run 指定新目录")
    check_runtime()
    write(path, config)
    print(
        f"[{mode}] {run} train={len(train)} test={len(test)} budget={cfg.budget} depth={cfg.depth} temperature={backend.temperature}",
        flush=True,
    )
    folder = run / METHOD
    folder.mkdir(exist_ok=True)
    write(folder / "thresholds.json", THRESHOLDS)
    print(f"[{METHOD}] 固定熵阈值 {THRESHOLDS}", flush=True)
    phase(folder, backend, cfg, train, True)
    result = phase(folder, backend, cfg, test, False)
    report(run, {METHOD: result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("mock", "smoke", "full"), nargs="?", default="full"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = args.run or Path(f"runs/v4-tree-h0.8-0.9-{args.mode}-{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"目录正在运行 {run}") from None
        experiment(run, args.mode, Config(seed=args.seed))


if __name__ == "__main__":
    main()
