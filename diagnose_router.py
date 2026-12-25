"""Read aligned Puppeteer and Tree-GRPO logs. No model, network or training imports."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles
from struct import pack, unpack


def float32(x):
    return unpack("f", pack("f", x))[0]


def tv(p, q):
    return sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


def summarize_decisions(decisions, n):
    probs = [d["prob"] for d in decisions]
    if not probs or any(len(p) != n for p in probs):
        raise ValueError("概率向量与动作池不匹配")
    center = list(map(mean, zip(*probs, strict=True)))
    uniform = [1 / n] * n
    # PyTorch compares a float32 tensor against the scalar threshold.
    fallback = sum(max(p) <= float32(2 / n) for p in probs)
    return {
        "n": len(probs),
        "fallback": fallback,
        "tv_uniform": mean(tv(p, uniform) for p in probs),
        "tv_center": mean(tv(p, center) for p in probs),
        "entropy": mean(d["entropy"] for d in decisions),
        "pmax": mean(max(p) for p in probs),
        "top": Counter(d["top_action"] for d in decisions),
    }


def gradient_terms(row, actions):
    """Squared norms and dot product in the space of logged decision logits.

    REINFORCE counts a shared prefix once per finalized trajectory. Entropy
    counts it once per decision. An appended terminal action is a separate
    forward pass and its distribution isn't logged. Exclude that pass.
    """
    returns = defaultdict(float)
    for leaf in row["leaves"]:
        for i, value in zip(
            leaf["path"], leaf["returns"][: len(leaf["path"])], strict=True
        ):
            returns[i] += value
    by_parent = defaultdict(Counter)
    for i, edge in enumerate(row["edges"]):
        by_parent[edge["parent"]][edge["action"]] += returns[i]
    pg2 = ent2 = dot = 0.0
    skipped = 0
    for d in row["decisions"]:
        p = d["prob"]
        weights = by_parent[d["parent"]]
        # Categorical.log_prob clamps near saturation. Skip these states.
        if any(
            a in weights and not 2**-23 < x < 1 - 2**-23
            for a, x in zip(actions, p, strict=True)
        ):
            skipped += 1
            continue
        total = sum(weights.values())
        # Loss contains +sum p log(p+eps), not normalized entropy.
        dh = [math.log(x + 1e-10) + x / (x + 1e-10) for x in p]
        center = sum(x * y for x, y in zip(p, dh, strict=True))
        for name, x, y in zip(actions, p, dh, strict=True):
            pg = total * x - weights[name]
            ent = x * (y - center)
            pg2 += pg * pg
            ent2 += ent * ent
            dot += pg * ent
    return pg2, ent2, dot, skipped


def branch_agreement(rows):
    """Descriptive within-fork ranking only. No causal or off-policy inference."""
    wins = comparisons = forks = 0
    for row in rows:
        values = defaultdict(list)
        for leaf in row["leaves"]:
            for i in leaf["path"]:
                values[i].append(leaf["ok"])
        siblings = defaultdict(list)
        for i, e in enumerate(row["edges"]):
            siblings[e["parent"]].append((e["prob"], mean(values[i])))
        for group in siblings.values():
            forks += int(len(group) > 1)
            for i, (p, v) in enumerate(group):
                for q, w in group[:i]:
                    if p != q and v != w:
                        comparisons += 1
                        wins += int((p - q) * (v - w) > 0)
    return wins, comparisons, forks


def token_report(rows):
    usage = Counter()
    for row in rows:
        usage.update(row["usage"])
    print(
        f"Token 合计  Agent={sum(r['agent_tokens'] for r in rows)}"
        f"  输入={usage['prompt']}  输出={usage['completion']}"
        f"  编码器={usage['encoder_tokens']}  路径累计={sum(r['logical_tokens'] for r in rows)}"
    )


def tree_report(run, split, last, cfg):
    files = sorted((run / "tree_grpo" / split).glob("[0-9][0-9][0-9].json"))
    if not files:
        return
    rows = [json.loads(f.read_text()) for f in files[-last:]]
    low, high = cfg["config"]["low"], cfg["config"]["high"]
    print(
        f"\n{run}  Tree-GRPO  {split}  最近 {len(rows)}/{len(files)} 题  阈值={low:g}, {high:g}"
    )
    token_report(rows)
    ds = [d for r in rows for d in r["decisions"]]
    for tag, group in (
        ("全部", ds),
        ("根节点", [d for d in ds if d["parent"] == -1]),
        ("后续", [d for d in ds if d["parent"] != -1]),
    ):
        if not group:
            continue
        target = Counter(d["wanted"] for d in group)
        actual = Counter(d["actual"] for d in group)
        limited = sum(d["actual"] < d["wanted"] for d in group)
        repeats = sum(len(set(d["selected"])) < d["actual"] for d in group)
        print(
            f"{tag}  决策={len(group)}  目标叉数={dict(sorted(target.items()))}"
            f"  实际叉数={dict(sorted(actual.items()))}  缩减={limited}  兄弟重复={repeats}"
        )
        if split == "train" and len(group) >= 3:
            hs = sorted(d["entropy"] for d in group)
            q1, q2 = quantiles(hs, n=3, method="inclusive")
            print(f"  训练熵  1/3分位={q1:.6f}  2/3分位={q2:.6f}")


def report(run, split, last):
    cfg = json.loads((run / "config.json").read_text())
    tree_report(run, split, last, cfg)
    for method in ("puppeteer", "puppeteer_budget"):
        if method in cfg["methods"]:
            report_puppeteer(run, split, last, cfg, method == "puppeteer_budget")


def report_puppeteer(run, split, last, cfg, budget):
    method = "puppeteer_budget" if budget else "puppeteer"
    title = "Puppeteer-Budget" if budget else "Puppeteer"
    files = sorted((run / method / split).glob("[0-9][0-9][0-9].json"))
    if not files:
        return
    actions = cfg["actions"]
    n = len(actions)
    rows = [json.loads(f.read_text()) for f in files[-last:]]
    print(
        f"\n{run}  {title}  {split}  最近 {len(rows)}/{len(files)} 题  N={n}  均匀={1 / n:.2%}  阈值={2 / n:.2%}"
    )
    token_report(rows)
    all_d = [d for r in rows for d in r["decisions"]]
    if budget:
        wanted = Counter(d["wanted"] for d in all_d)
        actual = Counter(d["actual"] for d in all_d)
        print(
            f"平均路径数={mean(len(r['leaves']) for r in rows):.2f}  "
            f"候选数={dict(sorted(wanted.items()))}  执行数={dict(sorted(actual.items()))}"
        )
    for tag, ds in [
        ("全部", all_d),
        ("根节点", [d for d in all_d if d["parent"] == -1]),
        ("后续", [d for d in all_d if d["parent"] != -1]),
    ]:
        if not ds:
            continue
        s = summarize_decisions(ds, n)
        print(
            f"{tag}  加权采样={s['fallback']}/{s['n']} ({s['fallback'] / s['n']:.1%})"
            f"  H={s['entropy']:.4f}  pmax={s['pmax']:.4f}"
            f"  距均匀TV={s['tv_uniform']:.4f}  距组内均值TV={s['tv_center']:.4f}"
        )
        if tag == "根节点":
            print("根节点概率第一名", dict(s["top"]))
    wins, pairs, forks = branch_agreement(rows)
    print(
        f"多分支节点={forks}  概率较高者子树正确率也较高={wins}/{pairs} 对（排除平局，仅描述已执行分支）"
        if pairs
        else f"多分支节点={forks}  无可区分的兄弟对"
    )
    if split == "train":
        pg2, ent2, dot, skipped = map(
            sum, zip(*(gradient_terms(r, actions) for r in rows), strict=True)
        )
        if pg2 and ent2:
            print(
                f"已记录决策的 logits 梯度  熵项/策略项范数比={math.sqrt(ent2 / pg2):.4g}"
                f"  余弦={dot / math.sqrt(ent2 * pg2):+.4f}  跳过饱和决策={skipped}"
            )
        else:
            print(f"梯度范数为零，无法比较。跳过饱和决策={skipped}")
        print("仅估算决策 logits，未计额外补终止的前向。训练中各题权重在变化。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        nargs="?",
        type=Path,
        help="例如 runs/aligned-web-full-7，默认列出所有 aligned 运行",
    )
    parser.add_argument("--last", type=int, default=0, help="每阶段最近几题，默认全部")
    args = parser.parse_args()
    if args.last < 0:
        parser.error("--last 应为非负整数")
    runs = (
        [args.run]
        if args.run
        else sorted(
            p
            for prefix in ["aligned-", "fair-v3-", "puppeteer-budget-"]
            for p in Path("runs").glob(prefix + "*/")
        )
    )
    found = False
    for run in runs:
        if (run / "config.json").exists():
            found = True
            for split in ("train", "aime25"):
                report(run, split, args.last)
    if not found:
        parser.error("未找到 aligned 实验配置，请从项目根目录运行并指定实验目录")


if __name__ == "__main__":
    main()
