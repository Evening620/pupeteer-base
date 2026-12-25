"""Budget-matched V1.5 REINFORCE and hierarchical Tree-GRPO."""

from collections import Counter
from dataclasses import dataclass, replace
from math import log
from types import SimpleNamespace

import torch

from aligned.agents import Ledger
from aligned.rollout import extra_slots, generation_reserve, routing_stats, tree_draws
from comparison.agents import ACTIONS
from comparison.data import correct
from comparison.rollout import Step, auxiliary, credit, entropy, pick, width
from pilot.runtime import STOP, seed
from pilot.sampling import masked, update

from .agents import execute
from .router import OFFLINE, PathState, Text, encode_node

METHODS = ("puppeteer_budget", "tree_grpo")
POOL = SimpleNamespace(actions=OFFLINE)


@dataclass(frozen=True)
class Config:
    seed: int = 7
    data_seed: int = 2025
    depth: int = 5
    budget: int = 32
    lr: float = 1e-5
    entropy: float = 0.05
    epochs: int = 2
    recover: float = 0.05
    detect: float = 0.1
    fix: float = 0.2
    scale: int = 24000
    penalty: float = 0.1
    max_tokens: int = 3072


def draw(p, mask, rng, base, extra, h, limits):
    if base:
        ids = pick(p, 3, rng, True)
        wanted = len(ids)
        ids = ids[: 1 + extra]
        draws = [(mask, None) for _ in ids]
    else:
        wanted = width(h, SimpleNamespace(**limits))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(rng)
            ids, draws = tree_draws(p, min(wanted, 1 + extra))
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("Empty or repeated sibling selection")
    return wanted, [
        (a, mask & remaining, conditional)
        for a, (remaining, conditional) in zip(ids, draws, strict=True)
    ]


@torch.no_grad()
def rollout(net, backend, problem, method, rng, cfg, thresholds):
    base = method == METHODS[0]
    ledger = Ledger(backend, cfg.budget, rng, POOL)
    q = backend.encode(Text(problem))
    frontier = [(PathState(problem, aime=True), [], 0)]
    edges, records, states, decisions, leaves = [], [], [], [], []

    def finish(state, path, cost):
        answer = state.submission
        leaves.append(
            {
                "path": path,
                "tokens": cost,
                "answer": answer,
                "aggregation": "direct" if answer else "empty",
            }
        )

    for depth in range(cfg.depth):
        active, free = len(frontier), ledger.free
        if not active or free < active:
            break
        final = depth + 1 == cfg.depth or free < 2 * active
        # No per-leaf LLM aggregation. Reserve a second call for each possible tool
        # instead. The final V1.5 mask excludes tools, so each slot costs at most one.
        extra = (
            free - active
            if final
            else extra_slots(free, active, active, cfg.depth - depth)
        )
        nodes = []
        for state, path, cost in frontier:
            features = state.structure(cfg.depth, cfg.budget, free, active, final)
            x = encode_node(backend, q, state, features)
            legal = state.legal(final)
            mask = torch.tensor([a in legal for a in ACTIONS])
            p = masked(net, x[None], mask)[0]
            nodes.append(
                (entropy(p, len(legal)), state, path, cost, features, x, mask, p)
            )
        pending = []
        for h, state, path, cost, features, x, mask, p in sorted(
            nodes, key=lambda n: -n[0]
        ):
            parent = path[-1] if path else -1
            limits = None if base else thresholds
            wanted, draws = draw(
                p, mask, seed(rng, path, "router"), base, extra, h, limits
            )
            decisions.append(
                {
                    "parent": parent,
                    "depth": depth,
                    "final": final,
                    "available_extra": extra,
                    "features": features,
                    "entropy": h,
                    "entropy_nats": h * log(int(mask.sum())),
                    "legal_count": int(mask.sum()),
                    "pmax": float(p.max()),
                    "top_action": ACTIONS[int(p.argmax())],
                    "prob": p.tolist(),
                    "thresholds": limits,
                    "selected": [ACTIONS[t[0]] for t in draws],
                    "wanted": wanted,
                    "actual": len(draws),
                }
            )
            extra -= len(draws) - 1
            for a, draw_mask, conditional in draws:
                i = len(edges)
                edges.append(
                    Step(
                        parent,
                        state,
                        x,
                        draw_mask,
                        a,
                        float(p[a]),
                        0,
                        root=i if parent < 0 else edges[parent].root,
                    )
                )
                pending.append((i, path + [i], cost, h, len(draws), conditional))
        required = sum(generation_reserve(edges[i].role) for i, *_ in pending)
        if required > free:
            raise RuntimeError("Unfunded generation")
        # Protect other actions and, if affordable, their next step from optional repairs.
        continuing = sum(edges[i].role != STOP for i, *_ in pending)
        ledger.reserved = min(free, required + (0 if final else continuing))
        frontier = []
        for i, path, cost, h, k, conditional in pending:
            e = edges[i]
            ledger.reserved -= generation_reserve(e.role)
            first = len(ledger.calls)
            nxt, output, success, e.tokens = execute(ledger, e.state, e.role)
            nxt = replace(nxt, parent_width=k, parent_entropy=h, parent_prob=e.old)
            states.append(nxt)
            records.append(
                {
                    "parent": e.parent,
                    "action": e.role,
                    "prob": e.old,
                    "draw_prob": conditional,
                    "tokens": e.tokens,
                    "output": output,
                    "answer": nxt.answer,
                    "verdict": nxt.verdict,
                    "malformed": nxt.malformed,
                    "success": None
                    if success is None
                    else ("Success" if success else "Failed"),
                    "call_ids": list(range(first, len(ledger.calls))),
                }
            )
            if final or e.role == STOP:
                finish(nxt, path, cost + e.tokens)
            else:
                frontier.append((nxt, path, cost + e.tokens))
        ledger.reserved = 0
    for state, path, cost in frontier:
        finish(state, path, cost)
    return ledger, edges, records, states, decisions, leaves


def run_question(net, opt, backend, row, method, cfg, limits):
    before = backend.usage.copy()
    train = opt is not None
    rng = seed(cfg.seed, row["id"], "train" if train else "test")
    ledger, edges, records, states, decisions, leaves = rollout(
        net, backend, row["problem"], method, rng, cfg, limits
    )
    usage = backend.usage - before
    assert usage["calls"] == len(ledger.calls) <= cfg.budget
    # V1.5 plurality: first in traversal order wins ties. Never vote on tool stdout.
    votes = Counter(l["answer"] for l in leaves if l["answer"])
    prediction = votes.most_common(1)[0][0] if votes else ""
    gold = row["answer"]
    for leaf in leaves:
        leaf["ok"] = int(correct(leaf["answer"], gold))
        leaf["reward"] = leaf["ok"] * (
            1 - cfg.penalty * min(1, leaf["tokens"] / cfg.scale)
        )
    metrics = {}
    if train:
        algo = "puppeteer" if method == METHODS[0] else "tree_grpo"
        if algo == "tree_grpo":
            for e, nxt in zip(edges, states, strict=True):
                if not nxt.malformed or e.role == "critique":
                    e.event, e.bonus = auxiliary(e, nxt, gold, cfg)
        # Root baseline uses original probabilities. The GRPO ratio uses the
        # conditional probability given all earlier sibling selections.
        credit(edges, leaves, algo)
        for e, record in zip(edges, records, strict=True):
            if algo == "tree_grpo":
                e.old = record["draw_prob"]
            record.update(
                value=e.value,
                baseline=e.baseline,
                advantage=e.advantage,
                weight=e.weight,
                event=e.event,
                bonus=e.bonus,
            )
        metrics = update(net, opt, edges, algo, cfg)
    result = dict(
        id=row["id"],
        prediction=prediction,
        ok=int(correct(prediction, gold)),
        any_correct=max(l["ok"] for l in leaves),
        valid_votes=votes.total(),
        unused_calls=ledger.free,
        usage=dict(usage),
        agent_tokens=usage["prompt"] + usage["completion"],
        logical_tokens=sum(l["tokens"] for l in leaves),
        decisions=decisions,
        edges=records,
        leaves=leaves,
        generations=ledger.calls,
        **metrics,
    )
    result["routing"] = routing_stats([result], POOL)
    return result
