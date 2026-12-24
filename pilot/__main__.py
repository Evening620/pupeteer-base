"""Run from the Puppeteer directory with python -m pilot --help."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

from .data import BASE, prepare, read


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write(f, record):
    f.write(json.dumps(record, allow_nan=False) + "\n")
    f.flush()


def rows(split, n, mock):
    if mock:
        offset = {"train": 0, "validate": 10000, "dev": 20000, "math500": 30000, "aime25": 40000}[
            split
        ]
        return [
            {
                "id": f"toy-{split}-{i}",
                "problem": f"{i + offset} + 1",
                "answer": str(i + offset + 1),
            }
            for i in range(n or 12)
        ]
    data = read(BASE / "data" / f"{split}.jsonl")
    if n > len(data):
        raise ValueError(f"Only {len(data)} tasks available in {split}")
    return data[: n or None]


def train(cfg, backend, net):
    import torch

    from .memory import fragments, shortlist
    from .report import SAMPLING, summarize
    from .runtime import ROLES, seed
    from .sampling import sample, update

    out = Path(cfg.run)
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "config.json",
        dict(
            **vars(cfg),
            agent=backend.agent,
            encoder=backend.encoder,
            feature="last_hidden_raw_chat_v1" if backend.raw_hidden else "l2",
            dim=backend.dim,
            roles=list(ROLES),
        ),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    records, stats = [], []
    start = time.monotonic()
    with (out / "train.jsonl").open("w") as f, (out / "fragments.jsonl").open("w") as fr:
        for i, row in enumerate(rows("train", cfg.n, cfg.mock), 1):
            edges, leaves, r = sample(net, backend, row, cfg, cfg.method, seed(cfg.seed, row["id"]))
            r.update(update(net, optimizer, edges, cfg.method, cfg))
            r.update(
                step=i,
                seed=cfg.seed,
                cumulative_tokens=backend.usage["prompt"] + backend.usage["completion"],
                seconds=time.monotonic() - start,
            )
            stats.append(r)
            trace = [
                {
                    "parent": e.parent,
                    "role": e.role,
                    "old": e.old,
                    "tokens": e.tokens,
                    "gate": e.state.gate,
                    "weight": e.weight,
                    "Q": e.value,
                    "local": e.local_adv,
                    "leaf": e.leaf_adv,
                    "used": e.advantage,
                }
                for e in edges
            ]
            write(f, dict(**r, paths=leaves, edges=trace))
            if cfg.method in ("flat", "tree", "tree_leaf"):
                for rec in fragments(edges, leaves, row["id"]):
                    records.append(rec)
                    write(fr, rec)
            print(
                f"{cfg.method} {i}  tokens={r['cumulative_tokens']}  leaves={r['leaves']}",
                flush=True,
            )
            if cfg.budget and r["cumulative_tokens"] >= cfg.budget:
                break
    torch.save(net.state_dict(), out / "router.pt")
    save(out / "candidates.json", shortlist(records, cfg.support, cfg.top))
    save(
        out / "training.json",
        {
            "tasks": len(stats),
            "usage": dict(backend.usage),
            "means": summarize(stats, SAMPLING),
            "seconds": time.monotonic() - start,
        },
    )


def probe(cfg, backend, net):
    from .report import SAMPLING, compare
    from .runtime import seed
    from .sampling import sample

    out = Path(cfg.run)
    methods = ["puppeteer", "flat", "tree"]
    by = {m: [] for m in methods}
    with (out / "probe.jsonl").open("x") as f:
        for row in rows("dev", cfg.n, cfg.mock):
            for m in methods:
                _, _, r = sample(net, backend, row, cfg, m, seed(cfg.seed, row["id"]))
                r.update(seed=cfg.seed)
                by[m].append(r)
                write(f, r)
    report = {}
    for m in methods[:2]:
        comp = compare(by["tree"], by[m], SAMPLING)
        comp["agent_saving"] = 1 - comp["agent_tokens"]["left"] / comp["agent_tokens"]["right"]
        comp["leaves_matched"] = all(a["leaves"] == b["leaves"] for a, b in zip(by["tree"], by[m]))
        report["tree_minus_" + m] = comp
    save(out / "probe.json", report)
    print(json.dumps(report, indent=2))


def validate(cfg, backend, net):
    from .memory import register, validate_one
    from .runtime import seed

    out = Path(cfg.run)
    candidates = json.loads((out / "candidates.json").read_text())
    pairs = []
    with (out / "pairs.jsonl").open("x") as f:
        if candidates:
            for row in rows("validate", cfg.n, cfg.mock):
                for pair in validate_one(
                    net, backend, row, cfg, seed(cfg.seed, row["id"]), candidates
                ):
                    pairs.append(pair)
                    write(f, pair)
    report = register(candidates, pairs, cfg)
    bank = [h for h in report if h["accepted"]]
    save(
        out / "validation.json",
        {
            "usage": dict(backend.usage),
            "reports": report,
            "min_pairs": cfg.min_pairs,
            "limit": cfg.n,
        },
    )
    save(out / "bank.json", bank)
    print(f"{len(candidates)} candidates, {len(bank)} accepted")


def evaluate(cfg, backend, net):
    from .diagnostics import RoutingAudit
    from .memory import run_path
    from .report import EVAL, compare, summarize
    from .runtime import seed

    out = Path(cfg.run)
    bank = json.loads((out / "bank.json").read_text()) if cfg.memory else []
    modes = ["off", "first", "on"] if bank else ["off"]
    if cfg.single:
        modes.append("single")
    if cfg.by_type and bank:
        modes.extend(
            m
            for m, is_fail in [("repair", True), ("regular", False)]
            if any((h["gate"] == "FAIL") == is_fail for h in bank)
        )
    by = {mode: [] for mode in modes}
    audit = RoutingAudit()
    args = [
        cfg.mock,
        backend.agent,
        backend.encoder,
        backend.dim,
        cfg.depth,
        cfg.max_tokens,
        cfg.penalty,
        cfg.scale,
    ]
    protocol = sha256(repr(args).encode()).hexdigest()
    with (out / f"{cfg.split}.jsonl").open("x") as f:
        for row in rows(cfg.split, cfg.n, cfg.mock):
            for mode in modes:
                result, _ = run_path(
                    net,
                    backend,
                    row,
                    cfg,
                    seed(cfg.seed, row["id"]),
                    bank,
                    mode,
                    audit=audit if mode == "off" else None,
                )
                result.update(seed=cfg.seed, protocol=protocol)
                by[mode].append(result)
                write(f, result)
    report = {
        "mock": cfg.mock,
        "split": cfg.split,
        "bank_size": len(bank),
        "n": len(by["off"]),
        "means": {m: summarize(v, EVAL) for m, v in by.items()},
        "correct": {m: sum(r["ok"] for r in v) for m, v in by.items()},
        "routing_off": audit.summary(),
    }
    save(out / f"{cfg.split}-routing.json", audit.rows)
    if bank:
        for m in ("off", "first"):
            report["on_minus_" + m] = compare(by["on"], by[m], EVAL)
    elif cfg.memory:
        report["status"] = "empty_bank_no_memory_test"
    for mode in ("single", "repair", "regular"):
        if mode in by:
            report[mode + "_minus_off"] = compare(by[mode], by["off"], EVAL)
    save(out / f"{cfg.split}.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("--modelscope", action="store_true")
    c = sub.add_parser("compare")
    for k in ["left", "right"]:
        c.add_argument("--" + k, nargs="+", required=True)
        c.add_argument(
            "--" + k + "-mode",
            choices=["off", "on", "first", "repair", "regular", "single"],
            default="off",
        )
    c.add_argument("--split", choices=["dev", "math500", "aime25"], default="dev")
    for name in ("train", "probe", "validate", "eval"):
        c = sub.add_parser(name)
        c.add_argument("run")
        c.add_argument("-n", type=int, default=0 if name == "eval" else 32, help="0 = entire split")
        if name == "train":
            c.add_argument("--mock", action="store_true")
            c.add_argument(
                "--method",
                choices=["puppeteer", "reinforce", "flat", "tree_leaf", "tree"],
                required=True,
            )
            for key, default in {
                "seed": 7,
                "width": 4,
                "workers": 1,
                "depth": 5,
                "max_tokens": 1536,
                "penalty": 0.1,
                "scale": 24000,
                "epochs": 2,
                "lr": 0.0001,
                "entropy": 0.01,
                "support": 3,
                "top": 2,
                "budget": 0,
            }.items():
                c.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
        if name == "validate":
            c.add_argument("--min-pairs", type=int, default=20)
        if name == "eval":
            c.add_argument("--split", choices=["dev", "math500", "aime25"], default="dev")
            c.add_argument("--memory", action="store_true")
            c.add_argument("--single", action="store_true")
            c.add_argument("--by-type", action="store_true")
    cfg = p.parse_args()
    if cfg.command == "prepare":
        return prepare(cfg.modelscope)
    if cfg.command == "compare":
        from .report import across

        return across(cfg.left, cfg.right, cfg.split, cfg.left_mode, cfg.right_mode)
    import torch

    from .runtime import ROLES, Backend
    from .sampling import network

    torch.set_num_threads(1)
    if cfg.n < 0:
        p.error("n must be nonnegative")
    if getattr(cfg, "by_type", False) and not cfg.memory:
        p.error("--by-type requires --memory")
    train_mode = cfg.command == "train"
    if not train_mode:
        saved = json.loads((Path(cfg.run) / "config.json").read_text())
        cfg = argparse.Namespace(**(saved | vars(cfg)))
    if (
        cfg.width < 4
        or cfg.width % 2
        or cfg.depth < 2
        or not 0 <= cfg.penalty < 1
        or min(cfg.max_tokens, cfg.epochs, cfg.scale, cfg.lr, cfg.support, cfg.top) <= 0
        or cfg.budget < 0
    ):
        p.error("Use an even width >=4, depth >=2, 0<=penalty<1 and positive hyperparameters")
    if not 1 <= getattr(cfg, "workers", 1) <= cfg.width:
        p.error("workers must be between 1 and width")
    backend = Backend(cfg.mock, cfg.max_tokens, getattr(cfg, "workers", 1))
    net = network(backend, cfg.seed)
    if train_mode:
        return train(cfg, backend, net)
    if (cfg.agent, cfg.encoder, cfg.dim, cfg.roles) != (
        backend.agent,
        backend.encoder,
        backend.dim,
        list(ROLES),
    ):
        p.error("Model configuration differs from training")
    net.load_state_dict(
        torch.load(Path(cfg.run) / "router.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    {"probe": probe, "validate": validate, "eval": evaluate}[cfg.command](cfg, backend, net)


if __name__ == "__main__":
    main()
