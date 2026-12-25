"""The aligned v2 Tree-GRPO scheduler with Puppeteer's original action policy.

Keep the adapter outside aligned/: its files are fingerprinted by ongoing runs.
The scheduling parity test compares complete trees for identical requested actions.
"""

import os
from contextlib import redirect_stdout
from copy import deepcopy
from math import log

import torch

from aligned.agents import History, Ledger, LocalAgent, new_problem, vote
from aligned.rollout import Branch, Router, score
from comparison.rollout import entropy
from pilot.runtime import STOP, seed

METHOD = "puppeteer_budget"


class BudgetRouter(Router):
    """Rank parents before sampling. Reuse the one encoder call per decision."""

    prepared = None

    def get_state_representation(self, info):
        if self.prepared is None:
            return super().get_state_representation(info)
        self.x = self.prepared
        return self.x[None], 0.0

    def select(self, info, x, limit):
        self.prepared = x
        try:
            # The upstream forward pass still constructs the differentiable
            # categorical log-probs, entropy and kept trajectories itself.
            return self.route(info, limit)
        finally:
            self.prepared = None


def extra_slots(free, paths, active, steps_left):
    """Reserve a final answer per path, a step per live path and room for later levels."""
    capacity = (free - paths - active) // 2
    target = max(active, (free - paths + active) // (1 + steps_left))
    return min(capacity, target - active)


def sample(router, cfg, question, rng):
    backend, pool = router.state_representation, router.pool
    actions = pool.actions
    ledger = Ledger(backend, cfg.budget, rng, pool)
    branches = [Branch(new_problem(question))]
    decisions, records = [], []
    for depth in range(cfg.depth):
        active = [
            b for b in branches if not b.path or records[b.path[-1]]["action"] != STOP
        ]
        if not active or ledger.free < len(branches) + len(active):
            break
        extra = extra_slots(ledger.free, len(branches), len(active), cfg.depth - depth)
        nodes = []
        with torch.no_grad():
            for branch in active:
                x = backend.encode(History(branch.info))
                p = router.policy_network(x[None])[0]
                nodes.append((entropy(p, len(actions)), branch, x))
        nodes.sort(key=lambda item: -item[0])
        pending = []
        for h, branch, x in nodes:
            _, p, ids, raw = router.select(branch.info, x, 1 + extra)
            parent = branch.path[-1] if branch.path else -1
            decisions.append(
                {
                    "depth": depth,
                    "parent": parent,
                    "entropy": h,
                    "entropy_nats": h * log(len(actions)),
                    "prob": p.tolist(),
                    "legal_count": len(actions),
                    "pmax": float(p.max()),
                    "top_action": actions[int(p.argmax())],
                    "sampled": [actions[i] for i in raw],
                    "selected": [actions[i] for i in ids],
                    "wanted": len(raw),
                    "actual": len(ids),
                    "available_extra": extra,
                }
            )
            extra -= len(ids) - 1
            for j, a in enumerate(ids):
                slot = len(branches) if j else max(0, branch.info.path_id)
                nxt = Branch(deepcopy(branch.info), (*branch.path, len(records)))
                nxt.info.path_id = nxt.info.workflow.path_id = slot
                if j:
                    branches.append(nxt)
                else:
                    branches[slot] = nxt
                record = {
                    "action": actions[a],
                    "parent": parent,
                    "agent": pool.roles[a],
                    "prob": float(p[a]),
                }
                records.append(record)
                pending.append((slot, a, record))
        if len(branches) != len(router.current_trajectories):
            raise RuntimeError("Puppeteer trajectory IDs diverged from scheduled paths")

        ledger.reserved = len(branches) + sum(actions[a] != STOP for _, a, _ in pending)
        for slot, a, record in sorted(pending, key=lambda item: item[0]):
            ledger.reserved -= int(actions[a] != STOP)
            first = len(ledger.calls)
            action = LocalAgent(a, ledger).execute(branches[slot].info)
            record.update(
                parameter=action.action.get("parameter"),
                success=action.success,
                tokens=sum(c["prompt"] + c["completion"] for c in ledger.calls[first:]),
                policy_tokens=action.tokens,
                cost=action.cost,
                call_ids=list(range(first, len(ledger.calls))),
                output=action.result["step_data"] or "",
            )
        ledger.reserved = 0

    leaves = []
    for b in branches:
        answer, tokens = ledger.aggregate(b.info, records[b.path[-1]]["action"])
        leaves.append(
            {
                "path": list(b.path),
                "answer": answer,
                "aggregate_call": len(ledger.calls) - 1,
                "tokens": tokens + sum(records[i]["tokens"] for i in b.path),
            }
        )
    return (
        ledger,
        branches,
        records,
        decisions,
        leaves,
        vote([leaf["answer"] for leaf in leaves]),
    )


def run_question(router, row, cfg):
    before = router.state_representation.usage.copy()
    rng = seed(cfg.seed, row["hash"])
    with (
        torch.random.fork_rng(devices=[]),
        open(os.devnull, "w") as sink,
        redirect_stdout(sink),
    ):
        torch.manual_seed(rng)
        ledger, branches, records, decisions, leaves, prediction = sample(
            router, cfg, row["problem"], rng
        )
        # Use exactly the aligned baseline reward, finalize_task and update.
        # Its REINFORCE path uses policy trajectories, not Tree-GRPO edges.
        return score(
            router,
            "puppeteer",
            cfg,
            row,
            before,
            ledger,
            branches,
            [],
            records,
            decisions,
            leaves,
            prediction,
        )
