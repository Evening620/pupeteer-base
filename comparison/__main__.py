"""Paired router training, frozen evaluation and resumable question logs."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import torch

from pilot import dual
from pilot.runtime import SKYWORK

from .agents import ACTIONS, ONLINE, OfflineBackend
from .data import SOURCES, TEST, TRAIN, datasets
from .rollout import METHODS, network, run_question
from .routing import WINDOW, csv_row, flat_metrics, routing_stats, write_csv

# Each pair is (reference, candidate). Positive savings mean the candidate used fewer tokens.
PAIRS = (
    ("puppeteer", "tree_grpo"),
    ("puppeteer_stable", "tree_grpo_stable"),
    ("puppeteer", "puppeteer_stable"),
    ("tree_grpo", "tree_grpo_stable"),
)


@dataclass(frozen=True)
class Config:
    seed: int = 7
    data_seed: int = 2025
    budget: int = 32
    depth: int = 5
    low: float = 0.98
    high: float = 0.997
    recover: float = 0.05
    detect: float = 0.10
    fix: float = 0.20
    lr: float = 0.0001
    entropy: float = 0.01
    stable_lr: float = 0.00001
    stable_entropy: float = 0.05
    epochs: int = 2
    scale: int = 24000
    penalty: float = 0.1
    max_tokens: int = 3072
    workers: int = 2


def method_config(cfg, method):
    if METHODS[method][1]:
        return replace(cfg, lr=cfg.stable_lr, entropy=cfg.stable_entropy)
    return cfg


def method_metadata(cfg, method):
    effective = method_config(cfg, method)
    algorithm, stable = METHODS[method]
    return {
        "algorithm": algorithm,
        "input_norm": "LayerNorm(affine=False)" if stable else "identity",
        "lr": effective.lr,
        "entropy": effective.entropy,
        "clip_grad_norm": 1.0,
        "optimizer_steps_per_question": 1 if algorithm == "puppeteer" else cfg.epochs,
    }


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def backend_for(cfg, mock):
    opts = {"max_tokens": cfg.max_tokens, "workers": cfg.workers}
    if mock:
        return OfflineBackend(mock=True, **opts), {}
    marker = Path("logs/skywork-ready.json")
    if not marker.exists():
        raise SystemExit("Run bash 01_serve.sh first and wait for SKYWORK READY.")
    meta = json.loads(marker.read_text())
    os.kill(meta["pid"], 0)
    if (meta["encoder"], meta["agent"], meta["endpoints"]) != (
        SKYWORK,
        dual.MODELS["agent"],
        dual.endpoints(0),
    ):
        raise SystemExit("Wrong model or endpoint in service record")
    for key in ("agent", "encoder"):
        url = meta["endpoints"]["AGENT_URL" if key == "agent" else "EMBED_URL"]
        if not dual.ready(url, meta[key]):
            raise SystemExit("Model not ready at " + url)
    os.environ.update(
        meta["endpoints"],
        AGENT_MODEL=meta["agent"],
        EMBED_MODEL=SKYWORK,
        EMBED_DIM="4096",
    )
    context = meta["context"]
    if context - cfg.max_tokens < 4096:
        raise SystemExit("Leave at least 4096 tokens for the prompt")
    return OfflineBackend(context=context, **opts), meta


def summarize(rows):
    usage, actions, events, forks, wanted = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    informative = 0
    for r in rows:
        usage.update(r["usage"])
        actions.update(e["action"] for e in r["edges"])
        events.update(e["event"] for e in r["edges"] if e.get("event"))
        values = defaultdict(list)
        for leaf in r["leaves"]:
            for i in leaf["path"]:
                values[i].append(leaf["ok"])
        for d in r["decisions"]:
            forks[d["actual"]] += 1
            wanted[d["wanted"]] += 1
            if d["actual"] > 1:
                child = [
                    (e["action"], mean(values[i]))
                    for i, e in enumerate(r["edges"])
                    if e["parent"] == d["parent"]
                ]
                informative += int(
                    len({a for a, _ in child}) > 1 and len({v for _, v in child}) > 1
                )
    tokens = sum(r["agent_tokens"] for r in rows)
    logical = sum(r["logical_tokens"] for r in rows)
    return {
        "n": len(rows),
        "routing": routing_stats(rows),
        "last5_routing": routing_stats(rows[-WINDOW:]),
        "correct": sum(r["ok"] for r in rows),
        "accuracy": mean(r["ok"] for r in rows),
        "any_correct_rate": mean(r["any_correct"] for r in rows),
        "mean_calls": usage["calls"] / len(rows),
        "max_calls": max(r["usage"]["calls"] for r in rows),
        "agent_tokens": tokens,
        "usage": dict(usage),
        "logical_tokens": logical,
        "prefix_reuse": 1 - tokens / max(1, logical),
        "actions": dict(actions),
        "actual_widths": dict(forks),
        "requested_widths": dict(wanted),
        "events": dict(events),
        "informative_forks": informative,
        "total_forks": sum(n for k, n in forks.items() if k > 1),
        "wall_seconds": sum(r["seconds"] for r in rows),
    }


def paired(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Unpaired rows")
    delta = [r["ok"] - l["ok"] for l, r in zip(left, right, strict=True)]
    wins, losses = delta.count(1), delta.count(-1)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {
        "candidate_wins": wins,
        "reference_wins": losses,
        "ties": delta.count(0),
        "accuracy_delta": mean(delta),
        "exact_mcnemar_p": p,
        "differences": {r["id"]: d for r, d in zip(right, delta) if d},
    }


def phase(folder, method, backend, cfg, rows, train):
    name = "train" if train else "aime25"
    logs = folder / name
    logs.mkdir(parents=True, exist_ok=True)
    cfg = method_config(cfg, method)
    net = network(backend.dim, cfg.seed, method)
    print(
        f"[阶段] {method} {name} lr={cfg.lr:g} entropy_coef={cfg.entropy:g} norm={net.input_norm}",
        flush=True,
    )
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr) if train else None
    checkpoint = folder / "checkpoint.pt"
    start = 0
    if train and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["done"]
    if not train:
        net.load_state_dict(
            torch.load(folder / "router.pt", map_location="cpu", weights_only=True)
        )
        net.eval().requires_grad_(False)
    results, table = [], []
    for i, row in enumerate(rows):
        path = logs / f"{i:03d}.json"
        resumed = i < start or (not train and path.exists())
        if resumed:
            record = json.loads(path.read_text())
            if record["id"] != row["id"]:
                raise ValueError(f"Mismatched log {path}")
        else:
            print(f"[开始] {method} {name} {i + 1}/{len(rows)} {row['id']}", flush=True)
            begin = time.monotonic()
            record = run_question(net, opt, backend, row, method, cfg, train)
            record["seconds"] = time.monotonic() - begin
            write(path, record)
            if train:
                temp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "done": i + 1,
                        "model": net.state_dict(),
                        "optimizer": opt.state_dict(),
                    },
                    temp,
                )
                temp.replace(checkpoint)
        results.append(record)
        window = routing_stats(results[-WINDOW:])
        table.append(csv_row(method, name, i + 1, record, window))
        if not resumed or i + 1 == len(rows):
            write_csv(folder / f"{name}-routing.csv", table)
        if not resumed:
            stats = record["routing"]
            print(
                f"{method} {name} {i + 1}/{len(rows)} {row['id']} calls={record['usage']['calls']} "
                f"leaves={len(record['leaves'])} tokens={record['agent_tokens']} ok={record['ok']} "
                f"H={stats['mean_entropy']:.5f} pmax={stats['mean_pmax']:.5f} "
                f"root_H={stats['root_entropy']:.5f} root_pmax={stats['root_pmax']:.5f} "
                f"top={stats['dominant_agent']}({stats['dominant_agent_share']:.1%}) "
                f"paths={stats['unique_paths']}/{stats['leaves']} "
                f"last5_paths={window['unique_paths']} last5_top_share={window['dominant_path_share']:.1%} "
                f"{record['seconds']:.1f}s",
                flush=True,
            )
    if train:
        temp = folder / "router.tmp"
        torch.save(net.state_dict(), temp)
        temp.replace(folder / "router.pt")
    write(folder / f"{name}.json", summarize(results))
    return results


def experiment(run, cfg, mode):
    mock = mode == "mock"
    if mock:
        toy = [
            {
                "id": f"toy-{i}",
                "hash": f"toy-{i}",
                "problem": f"{i} + 2",
                "answer": str(i + 2),
            }
            for i in range(14)
        ]
        train, test = toy[:10], toy[10:]
    else:
        print(f"[数据] 校验 {TRAIN} 训练集和 {TEST} 测试集", flush=True)
        train, test = datasets(cfg.data_seed)
        if mode == "smoke":
            train, test = train[:2], []
    print(
        f"[{mode}] 训练 {len(train)} 题，测试 {len(test)} 题，输出目录 {run}",
        flush=True,
    )
    backend, meta = backend_for(cfg, mock)
    files = sorted(Path(__file__).parent.glob("*.py")) + [
        Path(p)
        for p in (
            "pilot/runtime.py",
            "pilot/data.py",
            "pilot/sampling.py",
            "puppeteer/inference/policy/policy_core.py",
            "puppeteer/personas/personas.jsonl",
        )
    ]
    conf = {
        "mode": mode,
        "config": asdict(cfg),
        "methods": {method: method_metadata(cfg, method) for method in METHODS},
        "actions": list(ACTIONS),
        "masked": sorted(ONLINE),
        "memory": False,
        "encoder": meta.get("encoder"),
        "agent": meta.get("agent"),
        "context": meta.get("context"),
        "source": meta.get("source"),
        "verified": meta.get("verified"),
        "vllm": meta.get("vllm"),
        "python": sys.version,
        "torch": str(torch.__version__),
        "monty": version("pydantic-monty"),
        "grader": "aime-integer-0-999",
        "datasets": {}
        if mock
        else {
            name: {"repository": SOURCES[key][0], "sha256": SOURCES[key][2]}
            for name, key in (("train", TRAIN), ("test", TEST))
            if name == "train" or test
        },
        "code_sha256": hashlib.sha256(
            b"".join(f.read_bytes() for f in files)
        ).hexdigest(),
        "splits": {
            k: [[r["id"], r["hash"]] for r in rows]
            for k, rows in [("train", train), ("aime25", test)]
        },
    }
    manifest = run / "config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != conf:
            raise SystemExit(
                "Configuration, code or data changed. Choose a new run directory."
            )
    else:
        if any(p.name != ".lock" for p in run.iterdir()):
            raise SystemExit("Non-empty directory without a comparison manifest")
        write(manifest, conf)
    if not (run / "service.json").exists():
        write(run / "service.json", meta)
    report = {"mode": mode, "methods": conf["methods"]}
    overview = []
    for name, rows in [("train", train), ("aime25", test)]:
        if not rows:
            continue
        results = {}
        stage = report[name] = {}
        for method in METHODS:
            results[method] = phase(
                run / method, method, backend, cfg, rows, name == "train"
            )
            summary = stage[method] = summarize(results[method])
            overview.append(
                {
                    "split": name,
                    "method": method,
                    **conf["methods"][method],
                    "correct": summary["correct"],
                    "n": summary["n"],
                    "accuracy": summary["accuracy"],
                    "mean_calls": summary["mean_calls"],
                    "agent_tokens": summary["agent_tokens"],
                    **flat_metrics(summary["routing"]),
                    "last5_entropy": summary["last5_routing"]["mean_entropy"],
                    "last5_pmax": summary["last5_routing"]["mean_pmax"],
                    "last5_unique_paths": summary["last5_routing"]["unique_paths"],
                    "last5_dominant_path_share": summary["last5_routing"][
                        "dominant_path_share"
                    ],
                }
            )
            write_csv(run / "comparison.csv", overview)
            write(run / "comparison.json", report)
        pairs = stage["comparisons"] = {}
        for reference, candidate in PAIRS:
            left, right = stage[reference], stage[candidate]
            pair = pairs[f"{candidate}_vs_{reference}"] = {
                "reference": reference,
                "candidate": candidate,
                "agent_token_saving": 1
                - right["agent_tokens"] / max(1, left["agent_tokens"]),
                "encoder_token_saving": 1
                - right["usage"]["encoder_tokens"]
                / max(1, left["usage"]["encoder_tokens"]),
                "calls_delta": right["usage"]["calls"] - left["usage"]["calls"],
            }
            if name == "aime25":
                pair.update(paired(results[reference], results[candidate]))
        write(run / "comparison.json", report)
    print("Result:", run / "comparison.json", run / "comparison.csv")
    if test:
        for m in METHODS:
            s = report["aime25"][m]
            print(m, s["correct"], "/", s["n"], "tokens", s["agent_tokens"])
        print(report["aime25"]["comparisons"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["full", "mock", "smoke"], nargs="?", default="full"
    )
    parser.add_argument("run", type=Path, nargs="?")
    for key, value in asdict(Config()).items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(value), default=value
        )
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    run = args.pop("run") or Path(f"runs/aime4-{mode}-{args['seed']}")
    cfg = Config(**args)
    if not (
        2 <= cfg.budget <= 32
        and 2 <= cfg.depth <= 32
        and 0 < cfg.low < cfg.high <= 1
        and min(
            cfg.lr, cfg.scale, cfg.max_tokens, cfg.workers, cfg.epochs, cfg.stable_lr
        )
        > 0
        and 0 <= cfg.penalty < 1
        and min(cfg.entropy, cfg.stable_entropy, cfg.recover, cfg.detect, cfg.fix) >= 0
    ):
        parser.error(
            "Check budget (2–32), depth, entropy thresholds and positive hyperparameters"
        )
    torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(run, cfg, mode)


if __name__ == "__main__":
    main()
