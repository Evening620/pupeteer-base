"""Two matched routers, independent of the earlier four-arm experiment."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from comparison.__main__ import paired, summarize, write
from comparison.data import datasets
from comparison.routing import csv_row, write_csv
from pilot import dual
from pilot.runtime import SKYWORK

from .agents import MODEL, ROOT, LocalBackend, Pool
from .rollout import Router, routing_stats, run_question

METHODS = ("puppeteer", "tree_grpo")


@dataclass(frozen=True)
class Config:
    web: bool = False
    seed: int = 7
    data_seed: int = 2025
    depth: int = 4
    parallel: int = 3
    budget: int = 32
    low: float = 0.98
    high: float = 0.997
    recover: float = 0.05
    detect: float = 0.1
    fix: float = 0.2
    scale: int = 24000
    penalty: float = 0.1
    epochs: int = 2
    entropy: float = 0.01


def service(mock):
    if mock:
        return LocalBackend(mock=True), {}
    os.environ["PUPPETEER_ALIGNED"] = "1"
    marker = Path("logs/aligned-ready.json")
    if not marker.is_file():
        raise SystemExit("请先在另一个终端启动 bash 03_serve.sh 并等待 SKYWORK READY")
    data = json.loads(marker.read_text())
    urls = dual.endpoints(0)
    os.kill(data["pid"], 0)
    if (data["endpoints"], data["agent"], data["encoder"]) != (urls, MODEL, SKYWORK):
        raise SystemExit("模型或端口不匹配，请核对 03_serve.sh")
    for key, model in (("AGENT_URL", MODEL), ("EMBED_URL", SKYWORK)):
        if not dual.ready(urls[key], model):
            raise SystemExit(f"服务未就绪 {urls[key]}")
    os.environ.update(urls, AGENT_MODEL=MODEL, EMBED_MODEL=SKYWORK, EMBED_DIM="4096")
    return LocalBackend(max_tokens=4096), {
        k: data[k] for k in ("context", "vllm", "verified", "endpoints")
    }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def phase(folder, method, backend, cfg, rows, train):
    name = "train" if train else "aime25"
    logs = folder / name
    logs.mkdir(parents=True, exist_ok=True)
    router = Router(backend, cfg, train)
    net = router.policy_network
    checkpoint = folder / "checkpoint.pt"
    start = 0
    if train and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        router.optimizer.load_state_dict(saved["optimizer"])
        start = saved["done"]
    if not train:
        net.load_state_dict(
            torch.load(folder / "router.pt", map_location="cpu", weights_only=True)
        )
    results, table = [], []
    for i, row in enumerate(rows):
        path = logs / f"{i:03}.json"
        resumed = i < start or (not train and path.is_file())
        if resumed:
            record = json.loads(path.read_text())
            if record["id"] != row["id"]:
                raise ValueError(f"题目不匹配 {path}")
        else:
            print(f"[开始] {method} {name} {i + 1}/{len(rows)} {row['id']}", flush=True)
            begin = time.monotonic()
            record = run_question(router, row, method, cfg)
            record["seconds"] = time.monotonic() - begin
            write(path, record)
            if train:
                save(
                    checkpoint,
                    {
                        "done": i + 1,
                        "model": net.state_dict(),
                        "optimizer": router.optimizer.state_dict(),
                    },
                )
        results.append(record)
        window = routing_stats(results[-5:], router.pool)
        table.append(csv_row(method, name, i + 1, record, window))
        if not resumed or i + 1 == len(rows):
            write_csv(folder / f"{name}-routing.csv", table)
            r = record["routing"]
            print(
                f"{method} {name} {i + 1}/{len(rows)} {row['id']} calls={record['usage']['calls']} "
                f"tokens={record['agent_tokens']} prompt={record['usage'].get('prompt', 0)} "
                f"completion={record['usage'].get('completion', 0)} encoder={record['usage'].get('encoder_tokens', 0)} "
                f"ok={record['ok']} H={r['mean_entropy']:.5f} pmax={r['mean_pmax']:.5f} "
                f"root_H={r['root_entropy']:.5f} root_pmax={r['root_pmax']:.5f} "
                f"top={r['dominant_agent']}({r['dominant_agent_share']:.1%}) paths={r['unique_paths']}/{r['leaves']} "
                f"last5_paths={window['unique_paths']} last5_top_share={window['dominant_path_share']:.1%} {record['seconds']:.1f}s",
                flush=True,
            )
    if train:
        save(folder / "router.pt", net.state_dict())
    summary = summarize(results)
    summary.update(routing=routing_stats(results, router.pool), last5_routing=window)
    write(folder / f"{name}.json", summary)
    return results


def manifest(mode, cfg, train, test, meta):
    pool = Pool(cfg.web)
    files = []
    for folder in (
        "aligned",
        "comparison",
        "puppeteer/agent",
        "puppeteer/inference/policy",
        "puppeteer/utils",
        "puppeteer/tools",
        "puppeteer/model",
    ):
        files.extend(Path(folder).rglob("*.py"))
    files.extend(Path("puppeteer/prompts/general").glob("*.json*"))
    files.extend(
        Path(f)
        for f in (
            "pilot/data.py",
            "pilot/runtime.py",
            "pilot/sampling.py",
            "puppeteer/config/policy.json",
            "puppeteer/personas/personas.jsonl",
        )
    )
    return {
        "mode": mode,
        "methods": list(METHODS),
        "config": asdict(cfg),
        "service": meta,
        "splits": {
            s: [r["id"] for r in rows]
            for s, rows in (("train", train), ("aime25", test))
        },
        "data_hash": hashlib.sha256(
            json.dumps(train + test, sort_keys=True).encode()
        ).hexdigest(),
        "sources": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
            if not p.name.startswith("test_")
        },
        "upstream": "OpenBMB/ChatDev@b24e6e6bd00bb04d317e0447cb7acb1e4973c83a",
        "agent": MODEL,
        "encoder": SKYWORK,
        "temperature": 0.1,
        "top_p": 1,
        "max_tokens": 4096,
        "actions": list(pool.actions),
        "roles": list(pool.roles),
        "memory": False,
        "dynamic_mask": False,
        "answer_format": "AIME integer, FINAL ANSWER or boxed",
        "tools": {
            "python": "Monty",
            "file": "branch files",
            "web": "Tavily basic + arXiv" if cfg.web else "disabled",
        },
        "puppeteer": {
            "policy": json.loads((ROOT / "config/policy.json").read_text()),
            "device": "cpu",
            "threshold": 2 / len(pool.actions),
            "entropy": "sum per decision",
            "clip_grad": None,
        },
        "tree_grpo": {
            "replacement": False,
            "ratio": "conditional on earlier sibling draws",
            "clip_grad": 1.0,
            "clip_ratio": 0.2,
            "epochs": cfg.epochs,
            "entropy": cfg.entropy,
        },
        "torch_version": str(torch.__version__),
    }


def experiment(run, mode, cfg):
    mock = mode == "mock"
    if cfg.web and not mock and not os.getenv("TAVILY_API_KEY", "").strip():
        raise SystemExit("联网实验需先设置 TAVILY_API_KEY。离线对照请去掉 --web。")
    if mock:
        rows = [
            {"id": str(i), "problem": f"{i}+2", "hash": str(i), "answer": str(i + 2)}
            for i in range(8)
        ]
        train, test = rows[:6], rows[6:]
    else:
        train, test = datasets(cfg.data_seed)
        if mode == "smoke":
            train, test = train[:1], test[:1]
    backend, meta = service(mock)
    config = manifest(mode, cfg, train, test, meta)
    path = run / "config.json"
    if not path.exists() and any(p.name != ".lock" for p in run.iterdir()):
        raise SystemExit(f"目录 {run} 已有其他文件，请指定新的 --run 目录。")
    if path.exists() and json.loads(path.read_text()) != config:
        raise SystemExit(
            f"{path} 与当前配置、代码或数据不一致，请指定新的 --run 目录。"
        )
    write(path, config)
    print(
        f"[{mode}] {run} AIME24={len(train)} AIME25={len(test)} actions={config['actions']} web={cfg.web}",
        flush=True,
    )
    result = {}
    for method in METHODS:
        phase(run / method, method, backend, cfg, train, True)
        result[method] = phase(run / method, method, backend, cfg, test, False)
    report = paired(*(result[m] for m in METHODS))
    report["correct"] = {m: sum(r["ok"] for r in rows) for m, rows in result.items()}
    report["n"] = len(test)
    write(run / "paired.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("mock", "smoke", "full"), nargs="?", default="full"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--web",
        action="store_true",
        help="Enable Tavily Search/Extract and arXiv for both arms",
    )
    parser.add_argument("--graph", choices=("paper", "readme"), default="paper")
    parser.add_argument(
        "--low", type=float, default=Config.low, help="3 叉的归一化熵下限"
    )
    parser.add_argument(
        "--high", type=float, default=Config.high, help="4 叉的归一化熵下限"
    )
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if not 0 <= args.low < args.high <= 1:
        parser.error("需要 0 <= low < high <= 1")
    torch.set_num_threads(1)
    suffix = "web-" if args.web else ""
    if args.graph == "readme":
        suffix += "readme-"
    if (args.low, args.high) != (Config.low, Config.high):
        suffix += f"h{args.low}-{args.high}-"
    run = args.run or Path(f"runs/aligned-v2-{suffix}{args.mode}-{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"目录正在运行 {run}") from None
        depth, parallel = (4, 3) if args.graph == "paper" else (5, 4)
        experiment(
            run,
            args.mode,
            Config(
                web=args.web,
                seed=args.seed,
                depth=depth,
                parallel=parallel,
                low=args.low,
                high=args.high,
            ),
        )


if __name__ == "__main__":
    main()
