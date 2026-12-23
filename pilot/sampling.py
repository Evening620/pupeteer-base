"""One immutable state per node, one gradient record per executed policy edge."""

from dataclasses import dataclass
from math import log
from statistics import mean, pstdev

import torch

from puppeteer.inference.policy.policy_core import (
    MLP_PolicyNetwork,
    calculate_returns,
    select_agents_by_threshold,
)

from .data import grade
from .runtime import ROLES, STOP, State, seed


def network(backend, init_seed):
    torch.manual_seed(init_seed)
    return MLP_PolicyNetwork(backend.dim, len(ROLES))


def masked(net, x, mask):
    p = net(x) * mask
    return p / p.sum(-1, keepdim=True)


def select(p, width, rng, threshold=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(rng)
        if threshold:
            k = min(width, int((p > 0).sum()))
            return select_agents_by_threshold(p[None], len(ROLES), k, 3).flatten().tolist()
        return torch.multinomial(p, width, replacement=True).tolist()


@dataclass
class Edge:
    parent: int
    state: State
    x: torch.Tensor
    mask: torch.Tensor
    a: int
    old: float
    tokens: int
    weight: float = 0.0
    advantage: float = 0.0
    leaf_adv: float = 0.0
    local_adv: float = 0.0
    value: float = 0.0

    @property
    def role(self):
        return ROLES[self.a]


def outcome(state, gold, tokens, cfg):
    ok = grade(state.submission, gold, state.aime)
    # Count all agent input and output, including inherited prefix, for path utility.
    return {
        "ok": int(ok),
        "reward": int(ok) * (1 - cfg.penalty * min(tokens / cfg.scale, 1.0)),
        "tokens": tokens,
        "calls": len(state.history),
        "answer": state.submission,
    }


def credit(edges, leaves, method):
    """Flat and balanced tree have uniform leaf masses. Each shared edge is updated once."""
    rewards = [l["reward"] for l in leaves]
    mu, sd = mean(rewards), pstdev(rewards)
    groups, children = {}, {}
    for i, edge in enumerate(edges):
        children.setdefault(edge.parent, []).append(i)
    for leaf in leaves:
        for i in leaf["path"]:
            groups.setdefault(i, []).append(leaf)
    for i, group in groups.items():
        e = edges[i]
        e.weight = len(group) / len(leaves)
        e.value = mean(l["reward"] for l in group)
        e.leaf_adv = (e.value - mu) / (sd + 1e-6)
    for i, e in enumerate(edges):
        siblings = children[e.parent]
        if len(siblings) > 1:
            # Leave-one-out conditional baseline, same group scale as the leaf ablation.
            base = mean(edges[j].value for j in siblings if j != i)
        else:
            root = groups[i][0]["path"][0]
            others = [l["reward"] for l in leaves if l["path"][0] != root]
            base = mean(others) if others else mu
        e.local_adv = (e.value - base) / (sd + 1e-6)
        e.advantage = e.local_adv if method == "tree" else e.leaf_adv
    if method in ("reinforce", "puppeteer"):
        for e in edges:
            e.advantage = 0.0
        for leaf in leaves:
            rewards = [{"reward": 0.0} for _ in leaf["path"]]
            rewards[-1]["reward"] = leaf["reward"]
            returns = calculate_returns(rewards, 0.99, "cpu")
            for i, r in zip(leaf["path"], returns):
                edges[i].advantage += float(r) / len(groups[i])


def sample(net, backend, row, cfg, method, rng):
    """Flat: G independent paths. Tree: G/2 roots, two draws at each first child.
    Puppeteer: original threshold / no-replacement fallback with global path cap.
    """
    tree = method in ("tree", "tree_leaf")
    threshold = method == "puppeteer"
    edges, leaves, cache = [], [], {}
    before = backend.usage.copy()
    start = State(row["problem"])
    frontier = [(start, [], 0)]
    while frontier:
        following, planned, requests = [], [], []
        slots = cfg.width - len(leaves) - len(frontier)
        for state, path, cost in frontier:
            depth = len(path)
            if state not in cache:
                cache[state] = backend.encode(state)
            x = cache[state]
            mask = torch.tensor([a in state.legal() for a in ROLES])
            with torch.no_grad():
                p = masked(net, x[None], mask)[0]
            if threshold:
                k = slots + 1
            elif tree:
                k = cfg.width // 2 if depth == 0 else (2 if depth == 1 else 1)
            else:
                k = cfg.width if depth == 0 else 1
            picks = select(p, k, seed(rng, path, "router"), threshold)
            slots -= len(picks) - 1
            for a in picks:
                i = len(edges) + len(planned)
                planned.append(
                    (Edge(path[-1] if path else -1, state, x, mask, a, float(p[a]), 0), path, cost)
                )
                requests.append((state, ROLES[a], seed(rng, i, "agent")))
        # Draw all actions with fixed edge IDs before dispatch. Score on the main thread.
        for (edge, path, cost), (nxt, tokens) in zip(
            planned, backend.call_level(requests), strict=True
        ):
            i = len(edges)
            edge.tokens = tokens
            edges.append(edge)
            if edge.role == STOP or len(nxt.history) == cfg.depth:
                leaves.append(
                    dict(path=path + [i], **outcome(nxt, row["answer"], cost + tokens, cfg))
                )
            else:
                following.append((nxt, path + [i], cost + tokens))
        frontier = following
    credit(edges, leaves, method)
    usage = backend.usage - before
    actual = usage["prompt"] + usage["completion"]
    logical = sum(l["tokens"] for l in leaves)
    splits = {}
    for e in edges:
        splits.setdefault(e.parent, []).append(e)
    forks = [g for g in splits.values() if len(g) > 1]
    stats = dict(
        id=row["id"],
        method=method,
        **usage,
        agent_tokens=actual,
        leaves=len(leaves),
        logical_tokens=logical,
        reuse=1 - actual / max(1, logical),
        routes=len(edges),
        unique_routes=len({tuple(edges[i].a for i in l["path"]) for l in leaves}),
        unique_answers=len({l["answer"] for l in leaves if l["answer"]}),
        forks=len(forks),
        mixed_forks=sum(len({e.value for e in g}) > 1 for g in forks),
        all_wrong=int(not any(l["ok"] for l in leaves)),
        sample_acc=mean(l["ok"] for l in leaves),
        reward_std=pstdev(l["reward"] for l in leaves),
        nonzero=sum(abs(e.advantage) > 1e-6 for e in edges) / len(edges),
        sign_flip=sum(e.leaf_adv * e.local_adv < 0 for e in edges) / len(edges),
        entropy=mean(
            -sum(float(v) * log(float(v)) for v in p0 if v > 0)
            for p0 in masked(
                net, torch.stack([e.x for e in edges]), torch.stack([e.mask for e in edges])
            ).detach()
        ),
    )
    return edges, leaves, stats


def update(net, optimizer, edges, method, cfg):
    x = torch.stack([e.x for e in edges])
    masks = torch.stack([e.mask for e in edges])
    actions = torch.tensor([e.a for e in edges])
    old = torch.tensor([e.old for e in edges])
    adv = torch.tensor([e.advantage for e in edges])
    weight = torch.tensor([e.weight for e in edges])
    for _ in range(1 if method in ("reinforce", "puppeteer") else cfg.epochs):
        p = masked(net, x, masks)
        chosen = p[torch.arange(len(edges)), actions]
        if method in ("reinforce", "puppeteer"):
            gain = chosen.log() * adv
        else:
            ratio = chosen / old
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        entropy = -(p * p.clamp_min(1e-10).log()).sum(-1)
        loss = -((gain + cfg.entropy * entropy) * weight).sum()
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return {"loss": loss.item(), "grad_norm": norm.item()}
