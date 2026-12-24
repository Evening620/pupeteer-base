"""One question, one immutable prefix per node, one shared generation budget."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
from statistics import mean, pstdev

import torch

from pilot.runtime import STOP, seed
from pilot.sampling import Edge, masked, update
from puppeteer.inference.policy.policy_core import (
    MLP_PolicyNetwork,
    calculate_returns,
    select_agents_by_threshold,
)

from .agents import ACTIONS, ONLINE, SOLVE, Branch
from .data import correct
from .routing import routing_stats

# One dispatch table controls sampling, credit assignment and the optimization objective.
METHODS = {
    "puppeteer": ("puppeteer", False),
    "puppeteer_stable": ("puppeteer", True),
    "tree_grpo": ("tree_grpo", False),
    "tree_grpo_stable": ("tree_grpo", True),
}


class Router(MLP_PolicyNetwork):
    def __init__(self, dim, stable):
        super().__init__(dim, len(ACTIONS))
        # No new parameters. All four arms start with identical MLP weights.
        self.input_norm = (
            torch.nn.LayerNorm(dim, elementwise_affine=False)
            if stable
            else torch.nn.Identity()
        )

    def forward(self, x):
        return super().forward(self.input_norm(x))


def network(dim, init_seed, method="puppeteer"):
    torch.manual_seed(init_seed)
    return Router(dim, METHODS[method][1])


@dataclass
class Step(Edge):
    root: int = -1
    baseline: float = 0
    bonus: float = 0
    event: str = ""
    output: str = ""

    @property
    def role(self):
        return ACTIONS[self.a]


def entropy(p, legal_count=None):
    positive = p[p > 0].double()
    if len(positive) < 2:
        return 0.0
    return min(
        1.0,
        float(-(positive * positive.log()).sum()) / log(legal_count or len(positive)),
    )


def width(h, cfg):
    return 2 + int(h >= cfg.low) + int(h >= cfg.high)


def pick(p, k, rng, puppeteer):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(rng)
        if puppeteer:
            return (
                select_agents_by_threshold(
                    p[None], len(ACTIONS) - len(ONLINE), min(k, int((p > 0).sum())), 3
                )
                .flatten()
                .tolist()
            )
        # Independent samples keep old probabilities equal to the behavior policy.
        return torch.multinomial(p, k, replacement=True).tolist()


def auxiliary(edge, nxt, gold, cfg):
    s = edge.state
    if (
        edge.role == "critique"
        and nxt.verdict == "FAIL"
        and s.answer
        and not correct(s.answer, gold)
    ):
        return "detected", cfg.detect
    if edge.role in SOLVE and nxt.answer:
        if s.malformed:
            return "reformatted", cfg.recover
        if s.answer and not correct(s.answer, gold) and correct(nxt.answer, gold):
            return "corrected", cfg.fix
    return "", 0.0


def credit(edges, leaves, method):
    children = defaultdict(list)
    for i, e in enumerate(edges):
        children[e.parent].append(i)
    for leaf in leaves:
        edges[leaf["path"][-1]].value = leaf["reward"]
    # IDs are topological. A deep/bushy child gets one vote just like its siblings.
    for i in reversed(range(len(edges))):
        if i in children:
            edges[i].value = mean(edges[j].value for j in children[i])
    if METHODS[method][0] == "puppeteer":
        for leaf in leaves:
            trajectory = [{"reward": 0.0} for _ in leaf["path"]]
            trajectory[-1]["reward"] = leaf["reward"]
            for i, r in zip(
                leaf["path"], calculate_returns(trajectory, 0.99, "cpu"), strict=True
            ):
                edges[i].advantage += float(r) / len(leaves)
        for e in edges:
            e.weight = 1.0
        return
    roots = [edges[i] for i in children[-1]]
    root_base = sum(e.old * e.value for e in roots) / sum(e.old for e in roots)
    scale = max(0.1, pstdev(l["reward"] for l in leaves))
    for i, e in enumerate(edges):
        group = children[e.parent]
        e.weight = (1 if e.parent == -1 else edges[e.parent].weight) / len(group)
        if e.parent == -1:
            e.baseline = root_base
        elif len(group) > 1:
            e.baseline = mean(edges[j].value for j in group if j != i)
        else:
            other = [r.value for r in roots if r.root != e.root]
            e.baseline = mean(other) if other else root_base
        e.local_adv = (e.value - e.baseline) / scale
        e.advantage = e.local_adv + e.bonus


@torch.no_grad()
def rollout(net, backend, problem, method, rng, cfg):
    """No label enters the sampler, tools, stop rules, or vote."""
    before = backend.usage.copy()
    base = METHODS[method][0] == "puppeteer"
    remaining = cfg.budget
    frontier = [(Branch(problem, aime=True), [], 0)]
    edges, leaves, decisions, states = [], [], [], []
    for depth in range(cfg.depth):
        if not frontier:
            break
        n = len(frontier)
        # Reserve at least one continuation for every live branch. When affordable,
        # reserve a second one so critics and tools can be followed by a correction.
        final = depth + 1 == cfg.depth or remaining < 2 * n
        if depth == 0 and remaining < 4:
            final = True
        reserve = 1 if final else min(3, cfg.depth - depth, remaining // n)
        if depth == 0 and not final:
            reserve = min(reserve, remaining // 2)
        capacity = remaining // reserve
        if base:
            capacity = min(capacity, 6 - len(leaves))
        assert capacity >= n
        nodes = []
        for state, path, cost in frontier:
            x = backend.encode(state)
            legal = state.legal(final)
            mask = torch.tensor([a in legal for a in ACTIONS])
            p = masked(net, x[None], mask)[0]
            nodes.append((entropy(p, len(legal)), state, path, cost, x, mask, p))
        if not base:
            nodes.sort(key=lambda t: -t[0])
        pending, requests = [], []
        extra = capacity - n
        for h, state, path, cost, x, mask, p in nodes:
            wanted = 3 if base else width(h, cfg)
            k = min(wanted, extra + 1)
            ids = pick(p, k, seed(rng, path, "router"), base)
            extra -= len(ids) - 1
            parent = path[-1] if path else -1
            decisions.append(
                {
                    "parent": parent,
                    "entropy": h,
                    "entropy_nats": h * log(int(mask.sum())),
                    "legal_count": int(mask.sum()),
                    "pmax": float(p.max()),
                    "top_action": ACTIONS[int(p.argmax())],
                    "selected": [ACTIONS[a] for a in ids],
                    "feature_norm": float(x.norm()),
                    "prob": p.tolist(),
                    "wanted": wanted,
                    "actual": len(ids),
                    "depth": depth,
                    "final": final,
                }
            )
            for a in ids:
                i = len(edges) + len(pending)
                e = Step(
                    parent,
                    state,
                    x,
                    mask,
                    a,
                    float(p[a]),
                    0,
                    root=i if parent < 0 else edges[parent].root,
                )
                pending.append((e, path, cost))
                requests.append((state, e.role, seed(rng, i, "agent")))
        needed = sum(role != STOP for _, role, _ in requests)
        if needed > remaining:
            raise RuntimeError("Generation budget exhausted")
        remaining -= needed
        frontier = []
        for (e, path, cost), (nxt, tokens) in zip(
            pending, backend.call_level(requests), strict=True
        ):
            path = path + [len(edges)]
            e.tokens = tokens
            e.output = nxt.history[-1][1] if e.role != STOP else ""
            edges.append(e)
            states.append(nxt)
            if final or e.role == STOP:
                leaves.append(
                    {"path": path, "tokens": cost + tokens, "answer": nxt.submission}
                )
            else:
                frontier.append((nxt, path, cost + tokens))
    usage = backend.usage - before
    assert usage["calls"] == cfg.budget - remaining and not frontier
    return edges, leaves, states, decisions, usage


def run_question(net, optimizer, backend, row, method, cfg, train):
    rng = seed(cfg.seed, row["id"], "train" if train else "test")
    edges, leaves, states, decisions, usage = rollout(
        net, backend, row["problem"], method, rng, cfg
    )
    # Plurality among valid submissions. Ties break by first leaf in traversal order.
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
        if METHODS[method][0] == "tree_grpo":
            for e, s in zip(edges, states, strict=True):
                e.event, e.bonus = auxiliary(e, s, gold, cfg)
        credit(edges, leaves, method)
        metrics = update(net, optimizer, edges, METHODS[method][0], cfg)
    tokens = usage["prompt"] + usage["completion"]
    logical = sum(l["tokens"] for l in leaves)
    log_edges = [
        dict(
            parent=e.parent,
            action=e.role,
            prob=e.old,
            tokens=e.tokens,
            output=e.output,
            answer=s.answer,
            verdict=s.verdict,
            usage={} if e.role == STOP else s.generation,
            **(
                {
                    "value": e.value,
                    "baseline": e.baseline,
                    "advantage": e.advantage,
                    "weight": e.weight,
                    "event": e.event,
                    "bonus": e.bonus,
                }
                if train
                else {}
            ),
        )
        for e, s in zip(edges, states, strict=True)
    ]
    record = dict(
        id=row["id"],
        prediction=prediction,
        ok=int(correct(prediction, gold)),
        any_correct=max(l["ok"] for l in leaves),
        usage=dict(usage),
        agent_tokens=tokens,
        logical_tokens=logical,
        decisions=decisions,
        edges=log_edges,
        leaves=leaves,
        **metrics,
    )
    record["routing"] = routing_stats([record])
    return record
