"""Use the upstream REINFORCE implementation; share the AIME environment with Tree-GRPO."""

import os
import re
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import dataclass, replace
from math import log
from types import SimpleNamespace

import torch

from comparison.agents import ONLINE, SOLVE, TOOLS
from comparison.data import correct
from comparison.rollout import credit, entropy, width
from comparison.routing import routing_stats as offline_stats
from pilot.runtime import STOP, seed
from pilot.sampling import Edge, update
from puppeteer.inference.policy.REINFORCE_continuous import ReinforcePolicy

from .agents import (
    ROOT,
    History,
    Ledger,
    LocalAgent,
    Pool,
    marked_number,
    new_problem,
    number,
    valid_candidates,
    vote,
)


class Router(ReinforcePolicy):
    def __init__(self, backend, cfg, train):
        self.pool = Pool(cfg.web)
        ACTIONS, ROLES = self.pool.actions, self.pool.roles
        graph = SimpleNamespace(
            num=len(ACTIONS),
            hash_nodes=list(range(len(ACTIONS))),
            role_nodes=ROLES,
            terminator_agent_index=ACTIONS.index(STOP),
            search_agent_indices=self.pool.web_ids,
        )
        torch.manual_seed(cfg.seed)
        super().__init__(
            graph,
            None,
            ROOT / "config/policy.json",
            encoder=backend,
            max_steps=cfg.depth,
            device="cpu",
        )
        if not train:
            self.eval()
            self.policy_network.eval().requires_grad_(False)

    def get_state_representation(self, info):
        # The RM scalar is diagnostic-only in the release. vLLM provides the actual hidden state.
        self.x = self.state_representation.encode(History(info))
        return self.x[None], 0.0

    def route(self, info, limit):
        # GraphReasoningPath.split drops excess siblings after sampling. Drop their
        # unexecuted trajectories too, so path_id always indexes the executed branch.
        original = len(self.current_trajectories)
        indices = self.forward(info)
        probs = self.action_probs_history[-1].detach()
        keep = min(len(indices), limit)
        del self.current_trajectories[original + keep - int(info.path_id != -1) :]
        return self.x, probs, indices[:keep], indices


@dataclass
class Branch:
    info: object
    path: tuple = ()


@dataclass
class DecisionEdge(Edge):
    root: int = -1
    bonus: float = 0.0
    event: str = ""
    baseline: float = 0.0
    draw_prob: float = 0.0


def tree_draws(p, count):
    """Ordered sampling without replacement. Do not draw zero-mass actions."""
    count = min(count, int((p > 0).sum()))
    ids = torch.multinomial(p, count, replacement=False).tolist()
    remaining = torch.ones_like(p, dtype=torch.bool)
    draws = []
    for a in ids:
        draws.append((remaining.clone(), float(p[a] / p[remaining].sum())))
        remaining[a] = False
    return ids, draws


def auxiliary(role, previous, following, output, gold, cfg):
    old = number(previous.answers[-1]) if previous.answers else ""
    new = (
        number(following.answers[-1])
        if len(following.answers) > len(previous.answers)
        else ""
    )
    if (
        role == "critique"
        and old
        and not correct(old, gold)
        and re.search(
            r"\b(incorrect|wrong|mistake|error|invalid|miscalculated)\b",
            output,
            re.IGNORECASE,
        )
    ):
        return "detected", cfg.detect
    last = previous.workflow.workflow[-1] if previous.workflow.workflow else None
    malformed = (
        last
        and last.action["action"] in SOLVE
        and not marked_number(last.result["step_data"])
    )
    if new and malformed:
        return "reformatted", cfg.recover
    if old and not correct(old, gold) and correct(new, gold):
        return "corrected", cfg.fix
    return "", 0.0


def run_question(router, row, method, cfg):
    backend = router.state_representation
    before = backend.usage.copy()
    rng = seed(cfg.seed, row["hash"])
    with (
        torch.random.fork_rng(devices=[]),
        open(os.devnull, "w") as sink,
        redirect_stdout(sink),
    ):
        torch.manual_seed(rng)
        result = sample(router, method, cfg, row["problem"], rng)
        return score(router, method, cfg, row, before, *result)


def extra_slots(free, paths, active, steps_left):
    """Both uncapped algorithms reserve future levels with exactly this rule."""
    capacity = (free - paths - active) // 2
    target = max(active, (free - paths + active) // (1 + steps_left))
    return min(capacity, target - active)


def generation_reserve(action):
    return 0 if action == STOP else 2 if action in TOOLS | ONLINE else 1


def finalize_leaves(branches, records, ledger):
    # If tools needed the final spare calls, prioritize resolving conflicting
    # candidates. Never submit an empty candidate list or exceed the shared cap.
    values = [valid_candidates(b.info) for b in branches]
    nonempty = [i for i, v in enumerate(values) if v]
    priority = sorted(nonempty, key=lambda i: len(set(values[i])) <= 1)
    funded = set(priority[: ledger.free])
    leaves = []
    for i, b in enumerate(branches):
        call = None
        tokens = 0
        if not values[i]:
            answer, mode = "", "empty"
        elif i not in funded:
            answer, mode = vote(values[i]), "budget_vote"
        else:
            call = len(ledger.calls)
            answer, tokens = ledger.aggregate(b.info, records[b.path[-1]]["action"])
            mode = "aggregate" if answer else "invalid"
        leaves.append(
            {
                "path": list(b.path),
                "answer": answer,
                "candidates": values[i],
                "aggregation": mode,
                "aggregate_call": call,
                "tokens": tokens + sum(records[k]["tokens"] for k in b.path),
            }
        )
    return leaves


def sample(router, method, cfg, question, rng):
    """No reference answer reaches the agents, the budget scheduler or the vote."""
    base = method != "tree_grpo"
    capped = method == "puppeteer"
    backend = router.state_representation
    ACTIONS, ROLES = router.pool.actions, router.pool.roles
    ledger = Ledger(backend, cfg.budget, rng, router.pool)
    branches = [Branch(new_problem(question))]
    decisions, edges, records = [], [], []
    for depth in range(cfg.depth):
        active = [
            b for b in branches if not b.path or records[b.path[-1]]["action"] != STOP
        ]
        if not active or ledger.free < len(branches) + len(active):
            break
        if capped:
            extra = min(
                (ledger.free - len(branches) - len(active)) // 2,
                cfg.parallel - len(branches),
            )
        else:
            extra = extra_slots(
                ledger.free, len(branches), len(active), cfg.depth - depth
            )
        nodes = []
        for branch in active:
            if capped:
                nodes.append((branch, None, None, 0))
            else:
                x = backend.encode(History(branch.info))
                with torch.no_grad():
                    p = router.policy_network(x[None])[0]
                nodes.append((branch, x, p, entropy(p, len(ACTIONS))))
        if not capped:
            nodes.sort(key=lambda n: -n[3])
        pending = []
        for branch, x, p, h in nodes:
            if base:
                x, p, ids, raw = (
                    router.route(branch.info, 1 + extra)
                    if capped
                    else router.select(branch.info, x, 1 + extra)
                )
                h = entropy(p, len(ACTIONS))
                wanted = len(raw)
            else:
                wanted = width(h, cfg)
                ids, draws = tree_draws(p, min(1 + extra, wanted))
                raw = ids
            if not ids or len(set(ids)) != len(ids):
                raise RuntimeError("Empty or duplicate sibling draw")
            available_extra = extra
            extra -= len(ids) - 1
            parent = branch.path[-1] if branch.path else -1
            decisions.append(
                {
                    "parent": parent,
                    "available_extra": available_extra,
                    "depth": depth,
                    "entropy": h,
                    "entropy_nats": h * log(len(ACTIONS)),
                    "pmax": float(p.max()),
                    "top_action": ACTIONS[int(p.argmax())],
                    "prob": p.tolist(),
                    "sampled": [ACTIONS[a] for a in raw],
                    "selected": [ACTIONS[a] for a in ids],
                    "legal_count": len(ACTIONS),
                    "wanted": wanted,
                    "actual": len(ids),
                }
            )
            for j, a in enumerate(ids):
                idx = len(edges)
                slot = max(0, branch.info.path_id) if not j else len(branches)
                nxt = Branch(deepcopy(branch.info), (*branch.path, idx))
                nxt.info.path_id = slot
                nxt.info.workflow.path_id = slot
                if j:
                    branches.append(nxt)
                else:
                    branches[slot] = nxt
                edges.append(
                    DecisionEdge(
                        parent,
                        branch.info,
                        x,
                        torch.ones_like(p, dtype=torch.bool) if base else draws[j][0],
                        a,
                        float(p[a]),
                        0,
                        root=idx if parent < 0 else edges[parent].root,
                        draw_prob=0.0 if base else draws[j][1],
                    )
                )
                pending.append((idx, nxt))
        # Run existing paths first, then their new siblings, as in GraphReasoning.step.
        if base and len(branches) != len(router.current_trajectories):
            raise RuntimeError("Puppeteer trajectory IDs diverged from scheduled paths")
        required = sum(generation_reserve(ACTIONS[edges[i].a]) for i, _ in pending)
        # Each pending action owns a generation slot and one aggregation slot.
        # Successful tools require a second generation for the actual answer.
        # Fund those before any optional JSON/code repairs.
        if required > ledger.free:
            raise RuntimeError("Unfunded tool action")
        ledger.reserved = min(ledger.free, required + len(branches))
        for i, nxt in sorted(pending, key=lambda t: t[1].info.path_id):
            e = edges[i]
            role = ACTIONS[e.a]
            ledger.reserved -= generation_reserve(role)
            first = len(ledger.calls)
            action = LocalAgent(e.a, ledger).execute(nxt.info)
            e.tokens = sum(c["prompt"] + c["completion"] for c in ledger.calls[first:])
            e.state_after = nxt.info
            e.record = {
                "action": role,
                "parameter": action.action.get("parameter"),
                "parent": e.parent,
                "agent": ROLES[e.a],
                "prob": e.old,
                "tokens": e.tokens,
                "policy_tokens": action.tokens,
                "cost": action.cost,
                "success": action.success,
                "call_ids": list(range(first, len(ledger.calls))),
                "output": action.result["step_data"] or "",
            }
            if not base:
                e.record["draw_prob"] = e.draw_prob
        records.extend(edges[i].record for i, _ in pending)
        ledger.reserved = 0
    leaves = finalize_leaves(branches, records, ledger)
    return (
        ledger,
        branches,
        edges,
        records,
        decisions,
        leaves,
        vote([l["answer"] for l in leaves]),
    )


def score(
    router,
    method,
    cfg,
    row,
    before,
    ledger,
    branches,
    edges,
    records,
    decisions,
    leaves,
    prediction,
):
    gold = row["answer"]
    base = method != "tree_grpo"
    stats = {}
    for i, (b, leaf) in enumerate(zip(branches, leaves, strict=True)):
        ok = int(correct(leaf["answer"], gold))
        leaf["ok"] = ok
        if base:
            leaf["reward"] = 2 * ok - 1
            router.finalize_task({"path_id": i, "reward": leaf["reward"]}, b.info)
        else:
            leaf["reward"] = ok * (1 - cfg.penalty * min(1, leaf["tokens"] / cfg.scale))
    if base:
        for leaf, traj in zip(leaves, router.current_trajectories, strict=True):
            leaf["policy_actions"] = [t["action"] for t in traj]
            leaf["step_rewards"] = [float(t["reward"]) for t in traj]
            leaf["returns"] = router.calculate_returns(traj).tolist()
        stats["entropy_sum"] = sum(float(t.detach()) for t in router.entropy_history)
        stats.update(router.update())
        if router.training:
            stats["grad_norm"] = float(
                torch.cat(
                    [p.grad.flatten() for p in router.policy_network.parameters()]
                ).norm()
            )
        # Upstream eval() retains diagnostics between questions. Release the tensors.
        router.action_probs_history.clear()
        router.reward_from_rm.clear()
        router.previous_task = None
    elif router.training:
        for e, r in zip(edges, records, strict=True):
            e.event, e.bonus = auxiliary(
                r["action"], e.state, e.state_after, r["output"], gold, cfg
            )
        credit(edges, leaves, "tree_grpo")
        # Root baselines use the original policy. For the clipped ratio, both
        # old and new probabilities condition on the same earlier sibling draws.
        draws = [replace(e, old=e.draw_prob) for e in edges]
        stats.update(
            update(router.policy_network, router.optimizer, draws, "tree", cfg)
        )
        for e, r in zip(edges, records, strict=True):
            r.update(
                value=e.value,
                baseline=e.baseline,
                advantage=e.advantage,
                event=e.event,
                bonus=e.bonus,
            )
    usage = ledger.backend.usage - before
    for k in ("calls", "prompt", "completion", "tool_executions", "truncated"):
        usage.setdefault(k, 0)
    charged = [i for e in records for i in e["call_ids"]] + [
        l["aggregate_call"] for l in leaves if l["aggregate_call"] is not None
    ]
    if sorted(charged) != list(range(len(ledger.calls))):
        raise RuntimeError("Incomplete generation accounting")
    assert len(ledger.calls) == usage["calls"] <= cfg.budget
    result = dict(
        id=row["id"],
        budget=cfg.budget,
        unused_calls=cfg.budget - len(ledger.calls),
        valid_votes=sum(bool(l["answer"]) for l in leaves),
        vote_counts=dict(Counter(l["answer"] for l in leaves if l["answer"])),
        aggregation_counts=dict(Counter(l["aggregation"] for l in leaves)),
        prediction=prediction,
        ok=int(correct(prediction, gold)),
        any_correct=max(l["ok"] for l in leaves),
        usage=dict(usage),
        agent_tokens=usage["prompt"] + usage["completion"],
        logical_tokens=sum(l["tokens"] for l in leaves),
        edges=records,
        leaves=leaves,
        decisions=decisions,
        generations=ledger.calls,
        **stats,
    )
    result["routing"] = routing_stats([result], router.pool)
    return result


def routing_stats(rows, pool):
    result = offline_stats(rows)
    counts = Counter(
        e["action"] for r in rows for e in r["edges"] if e["action"] != STOP
    )
    total = max(1, counts.total())
    agents = {a: counts[a] for a in pool.actions if a != STOP}
    leaves = [leaf for row in rows for leaf in row["leaves"]]
    result.update(
        valid_votes=sum(bool(l["answer"]) for l in leaves),
        no_candidate=sum(l["aggregation"] == "empty" for l in leaves),
        budget_votes=sum(l["aggregation"] == "budget_vote" for l in leaves),
        invalid_aggregations=sum(l["aggregation"] == "invalid" for l in leaves),
        all_abstain=sum(not r["valid_votes"] for r in rows),
        repeated_siblings=sum(
            len(d["selected"]) != len(set(d["selected"]))
            for r in rows
            for d in r["decisions"]
        ),
        agent_counts=agents,
        agent_shares={k: v / total for k, v in agents.items()},
        dominant_agent=max(agents, key=agents.get) if counts else "",
        dominant_agent_share=max(agents.values()) / total,
        generation_counts=dict(
            Counter(g["agent"] for r in rows for g in r["generations"])
        ),
    )
    return result
