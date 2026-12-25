"""Train and evaluate only Puppeteer-Budget without touching the other runs."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import torch

from aligned.__main__ import Config, add_budget_metadata, manifest, phase, service
from aligned.agents import MODEL, LocalBackend
from aligned.results import report as write_report
from aligned.tools import check_runtime
from comparison.__main__ import write
from comparison.data import datasets
from pilot import dual
from pilot.runtime import SKYWORK

from .rollout import METHOD


def dedicated_service():
    os.environ["PUPPETEER_BUDGET"] = "1"
    marker = Path("logs/budget-ready.json")
    if not marker.is_file():
        raise SystemExit(
            "请先在空闲 GPU 上启动 bash 05_serve.sh，或使用 full --after 等待原实验结束。"
        )
    meta = json.loads(marker.read_text())
    os.kill(meta["pid"], 0)
    urls = dual.endpoints(0)
    if (meta["endpoints"], meta["agent"], meta["encoder"]) != (urls, MODEL, SKYWORK):
        raise SystemExit("Puppeteer-Budget 服务端口或模型不匹配")
    for key, model in (("AGENT_URL", MODEL), ("EMBED_URL", SKYWORK)):
        if not dual.ready(urls[key], model):
            raise SystemExit(f"服务未就绪 {urls[key]}")
    os.environ.update(urls, AGENT_MODEL=MODEL, EMBED_MODEL=SKYWORK, EMBED_DIM="4096")
    return LocalBackend(max_tokens=4096), {
        k: meta[k] for k in ("context", "vllm", "verified", "endpoints")
    }


def wait_for_reference(reference):
    lock = reference / ".lock"
    if not lock.is_file():
        raise SystemExit(f"没有找到 {lock}，请检查 --reference 参数")
    print(
        f"[等待] {reference} 结束前不会请求 vLLM。请保持 03_serve.sh 运行。", flush=True
    )
    # Only read the existing lock. A failed or interrupted run must not trigger inference.
    with lock.open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        if not (reference / "paired.json").is_file():
            raise SystemExit("原实验尚未完整结束，未使用其推理服务。")
    # A completed reference may be stale while a different seed or an older
    # version is still using the same service. Do not queue work on that GPU.
    for other in [
        *Path("runs").glob("aligned-*/.lock"),
        *Path("runs").glob("fair-v3-*/.lock"),
    ]:
        if other.resolve() == lock.resolve():
            continue
        with other.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(
                    f"{other.parent} 仍在运行，未请求 vLLM。请核对 --reference。"
                ) from None


def check_reference(reference, config):
    other = json.loads((reference / "config.json").read_text())
    if other.get("tree_grpo", {}).get("replacement") is not False:
        raise SystemExit("三组对比需要无放回采样的 aligned-v3 参考实验。")
    for key in (
        "mode",
        "data_hash",
        "splits",
        "actions",
        "roles",
        "memory",
        "dynamic_mask",
        "agent",
        "encoder",
        "tools",
        "answer_format",
        "protocol",
        "vote",
        "allocation",
        "puppeteer",
        "temperature",
        "top_p",
        "max_tokens",
    ):
        if other.get(key) != config[key]:
            raise SystemExit(
                f"参考实验 {reference} 的 {key} 不匹配，请使用对应的 aligned-v3 目录。"
            )
    for key in ("seed", "data_seed", "budget", "depth", "web"):
        if other["config"][key] != config["config"][key]:
            raise SystemExit(f"参考实验的 {key} 不匹配。")
    if other["sources"] != {
        k: v for k, v in config["sources"].items() if not k.startswith("budget/")
    }:
        raise SystemExit("参考实验的共享源码与当前版本不同，无法直接对照。")
    for key in ("context", "vllm", "verified"):
        if other["service"].get(key) != config["service"].get(key):
            raise SystemExit(f"参考实验的推理设置 {key} 不匹配。")


def compare(run, reference):
    config = json.loads((run / "config.json").read_text())
    check_reference(reference, config)
    results = {}
    for name in ("puppeteer", METHOD, "tree_grpo"):
        folder = (run if name == METHOD else reference) / name
        if not (folder / "aime25.json").exists():
            raise SystemExit(f"{folder} 测试未完成，请稍后重试。")
        rows = [
            json.loads((folder / "aime25" / f"{i:03d}.json").read_text())
            for i in range(len(config["splits"]["aime25"]))
        ]
        if [r["id"] for r in rows] != config["splits"]["aime25"]:
            raise ValueError("AIME25 题序不一致")
        results[name] = rows
    write_report(run, results, reference)


def experiment(run, mode, cfg, after, reference):
    if cfg.web and mode != "mock" and not os.getenv("TAVILY_API_KEY", "").strip():
        raise SystemExit("联网实验需设置 TAVILY_API_KEY")
    if mode == "mock":
        rows = [
            {"id": str(i), "problem": f"{i}+2", "hash": str(i), "answer": str(i + 2)}
            for i in range(8)
        ]
        train, test = rows[:6], rows[6:]
    else:
        train, test = datasets(cfg.data_seed)
        if mode == "smoke":
            train, test = train[:1], test[:1]
    auto_compare = after
    if after:
        wait_for_reference(reference)
        ref_config = json.loads((reference / "config.json").read_text())
        if ref_config.get("protocol") != "aime-v3":
            print(
                "[旧版] 仅复用 03_serve.sh 服务。新组沿用 v3 设置，不合并旧版成绩。",
                flush=True,
            )
            auto_compare = False
    if mode == "mock" or after:
        backend, meta = service(mode == "mock")
    else:
        backend, meta = dedicated_service()
    config = manifest(mode, cfg, train, test, meta)
    config["methods"] = [METHOD]
    del config["tree_grpo"]
    add_budget_metadata(config)
    if auto_compare:
        check_reference(reference, config)
    path = run / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise SystemExit(f"{path} 与本次实验不匹配，未覆盖已有结果。")
    else:
        if any(p.name != ".lock" for p in run.iterdir()):
            raise SystemExit(f"拒绝写入已有内容的目录 {run}")
        write(path, config)
    print(
        f"[{mode}] {METHOD} {run} 训练={len(train)} 测试={len(test)} 深度={cfg.depth} 预算={cfg.budget} 全局路径不限",
        flush=True,
    )
    check_runtime()
    phase(run / METHOD, METHOD, backend, cfg, train, True)
    test_rows = phase(run / METHOD, METHOD, backend, cfg, test, False)
    print(f"[完成] AIME25 {sum(r['ok'] for r in test_rows)}/{len(test_rows)}")
    if auto_compare:
        compare(run, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("mock", "smoke", "full", "compare"), nargs="?", default="full"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--budget", type=int, default=32, choices=range(3, 33), metavar="3..32"
    )
    parser.add_argument("--graph", choices=("paper", "readme"), default="paper")
    parser.add_argument("--web", action="store_true")
    parser.add_argument(
        "--after",
        action="store_true",
        help="等参考实验完整结束后再复用 03_serve 的服务",
    )
    parser.add_argument("--reference", type=Path, help="参考实验目录，旧版仅供等待服务")
    args = parser.parse_args()
    torch.set_num_threads(1)
    mode = "full" if args.mode == "compare" else args.mode
    suffix = (
        ("web-" if args.web else "")
        + ("readme-" if args.graph == "readme" else "")
        + (f"b{args.budget}-" if args.budget != 32 else "")
        + f"{mode}-{args.seed}"
    )
    run = Path(f"runs/puppeteer-budget-v3-{suffix}")
    reference = args.reference or Path(f"runs/aligned-v3-{suffix}")
    if args.after and not args.reference and not (reference / ".lock").exists():
        for prefix in ("aligned-v2", "aligned"):
            legacy = Path(f"runs/{prefix}-{suffix}")
            if (legacy / ".lock").is_file():
                reference = legacy
                break
    if run.resolve() == reference.resolve() or run.is_symlink():
        raise SystemExit("请分开参考目录和新实验目录")
    if args.mode == "compare" and not (run / "config.json").exists():
        raise SystemExit(f"未找到 {run}/config.json")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"已有任务使用 {run}") from None
        if args.mode == "compare":
            compare(run, reference)
            return
        cfg = Config(
            web=args.web,
            seed=args.seed,
            budget=args.budget,
            depth=4 if args.graph == "paper" else 5,
            parallel=None,
        )
        experiment(run, args.mode, cfg, args.after, reference)


if __name__ == "__main__":
    main()
