"""Mine two-call fragments. Validate interventions on disjoint problems before reuse."""

import itertools
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

import torch

from .data import grade
from .runtime import ROLES, STOP, State, seed
from .sampling import masked, outcome, select


def fragments(edges, leaves, qid):
    # Same entry and same role pair can appear in many descendants.
    seen = set()
    for leaf in leaves:
        for i, j in zip(leaf["path"], leaf["path"][1:]):
            e, f = edges[i], edges[j]
            if f.role == STOP or f.role == e.role or (i, f.role) in seen:
                continue
            if f.parent != i:
                raise ValueError("Disconnected path")
            seen.add((i, f.role))
            yield {
                "id": qid,
                "entry": i,
                "gate": e.state.gate,
                "actions": [e.role, f.role],
                "advantage": e.advantage,
                "cost": e.tokens + f.tokens,
                "value": e.value,
            }


def shortlist(records, support, k):
    groups = defaultdict(list)
    for r in records:
        groups[r["gate"], tuple(r["actions"])].append(r)
    by_gate = defaultdict(list)
    for (gate, actions), rows in groups.items():
        n = len({r["id"] for r in rows})
        adv = mean(r["advantage"] for r in rows)
        if n >= support and adv > 0:
            by_gate[gate].append(
                {
                    "gate": gate,
                    "actions": list(actions),
                    "tasks": n,
                    "count": len(rows),
                    "advantage": adv,
                    "cost": mean(r["cost"] for r in rows),
                }
            )
    return [
        h
        for group in by_gate.values()
        for h in sorted(group, key=lambda h: (-h["advantage"], h["cost"]))[:k]
    ]


def eligible(state, h, depth):
    return (
        h["gate"] == state.gate
        and len(state.history) + len(h["actions"]) <= depth
        and h["actions"][0] in state.legal()
    )


@torch.no_grad()
def run_path(
    net, backend, row, cfg, rng, bank=(), mode="off", snapshot=None, forced=(), audit=None
):
    """One deployment intervention per problem. Reservations never override legal masks."""
    before = backend.usage.copy()
    state, cost = (
        snapshot if snapshot else (State(row["problem"], row["id"].startswith("aime25-")), 0)
    )
    pending = list(forced)
    route, snapshots = [], []
    hit, aborted, routes, stop = None, 0, 0, False
    if mode == "single":
        pending = ["reasoning"]
    while len(state.history) < (1 if mode == "single" else cfg.depth):
        depth = len(state.history)
        legal = state.legal()
        snapshots.append((state, cost))
        if hit is None and mode not in ("off", "single"):
            candidates = [
                h
                for h in bank
                if eligible(state, h, cfg.depth)
                and (mode != "repair" or h["gate"] == "FAIL")
                and (mode != "regular" or h["gate"] != "FAIL")
            ]
            if candidates:
                hit = max(candidates, key=lambda h: h["lcb"])
                pending = hit["actions"][: 1 if mode == "first" else 2]
        if pending and pending[0] not in legal:
            pending.clear()
            aborted = 1
        if pending:
            action = pending.pop(0)
        else:
            routes += 1
            mask = torch.tensor([a in legal for a in ROLES])
            x = backend.encode(state)
            p = masked(net, x[None], mask)[0]
            draw = seed(rng, depth, "router")
            action = ROLES[select(p, 1, draw, True)[0]]
            if audit is not None:
                audit.observe(net, row["id"], depth, state.gate, mask, x, p, draw, action)
        route.append(action)
        if action == STOP:
            stop = True
            break
        state, tokens = backend.call(state, action, seed(rng, depth, "agent"))
        cost += tokens
    usage = backend.usage - before
    result = outcome(state, row["answer"], cost, cfg)
    result.update(
        id=row["id"],
        mode=mode,
        route=route,
        routes=routes,
        stopped=int(stop),
        hit=int(hit is not None),
        macro=hit["actions"] if hit else None,
        aborted=aborted,
        missing=int(not state.submission),
        usage=dict(usage),
        encoder_tokens=usage["encoder_tokens"],
        prompt=usage["prompt"],
        completion=usage["completion"],
        truncated=usage["truncated"],
    )
    if not forced and not snapshot:
        # These labels are computed offline after the trajectory has terminated.
        visited = [s for s, _ in snapshots]
        if not stop:
            visited.append(state)
        checks = [s for s in visited if s.verdict == "FAIL"]
        drafts = [s.answer for s in visited if s.answer]
        result.update(
            first_answer=drafts[0] if drafts else "",
            history=state.history,
            fail_seen=int(bool(checks)),
            false_alarm=int(any(grade(s.answer, row["answer"], state.aime) for s in checks)),
            recovered=int(
                bool(checks)
                and not grade(checks[0].answer, row["answer"], state.aime)
                and result["ok"]
            ),
            spoiled=int(
                bool(drafts) and grade(drafts[0], row["answer"], state.aime) and not result["ok"]
            ),
            repeated=sum(a == b for a, b in itertools.pairwise(route)),
            gate=hit["gate"] if hit else None,
        )
    return result, snapshots


def validate_one(net, backend, row, cfg, rng, candidates):
    free, snapshots = run_path(net, backend, row, cfg, rng)
    for h in candidates:
        # First eligible state only. No selection by correctness, gain or future feedback.
        snap = next((s for s in snapshots if eligible(s[0], h, cfg.depth)), None)
        if snap is None:
            continue
        macro, _ = run_path(net, backend, row, cfg, rng, snapshot=snap, forced=h["actions"])
        first, _ = run_path(net, backend, row, cfg, rng, snapshot=snap, forced=h["actions"][:1])
        yield {
            "id": row["id"],
            "gate": h["gate"],
            "actions": h["actions"],
            "prefix": len(snap[0].history),
            "diff": macro["reward"] - free["reward"],
            "extra": macro["reward"] - first["reward"],
            "delta_ok": macro["ok"] - free["ok"],
            "delta_tokens": macro["tokens"] - free["tokens"],
            "first_ok": first["ok"],
            "free_ok": free["ok"],
            "macro_ok": macro["ok"],
            "macro_tokens": macro["tokens"],
            "aborted": macro["aborted"],
            "same": int(
                free["route"][len(snap[0].history) : len(snap[0].history) + 2] == h["actions"]
            ),
        }


def register(candidates, pairs, cfg):
    # Only memory validation needs the Student t distribution.
    from scipy.stats import t

    reports = []
    for h in candidates:
        rows = [r for r in pairs if (r["gate"], r["actions"]) == (h["gate"], h["actions"])]
        n = len(rows)
        if n != len({r["id"] for r in rows}):
            raise ValueError("Repeated validation problem")

        def lower(key, rows=rows, n=n):
            d = [r[key] for r in rows]
            if n < 2:
                return None
            return float(
                mean(d) - t.ppf(1 - 0.05 / (2 * len(candidates)), n - 1) * stdev(d) / sqrt(n)
            )

        lcb, extra_lcb = lower("diff"), lower("extra")
        stats = {
            k: mean(r[k] for r in rows) if n else None
            for k in (
                "diff",
                "extra",
                "delta_ok",
                "delta_tokens",
                "macro_tokens",
                "same",
                "aborted",
            )
        }
        # A library entry must beat free routing. The stronger sequence claim is separate.
        accept = bool(
            n >= max(2, cfg.min_pairs)
            and lcb > 0
            and stats["macro_tokens"] <= cfg.scale
            and stats["aborted"] < 1
        )
        reports.append(
            dict(
                **h,
                **stats,
                n=n,
                lcb=lcb,
                extra_lcb=extra_lcb,
                accepted=accept,
                sequence_supported=bool(accept and extra_lcb > 0),
            )
        )
    return reports
