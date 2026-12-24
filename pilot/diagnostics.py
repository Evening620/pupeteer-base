"""Local counterfactuals on recorded off-policy evaluation states. No extra model calls."""

from collections import Counter
from statistics import mean

import torch

from .runtime import ROLES
from .sampling import masked, select


class RoutingAudit:
    def __init__(self):
        self.previous = {}
        self.rows = []

    def observe(self, net, qid, depth, gate, mask, x, p, draw, action):
        def alternative(feature):
            probs = masked(net, feature[None], mask)[0]
            pick = ROLES[select(probs, 1, draw, True)[0]]
            return {
                "action": pick,
                "same": int(pick == action),
                "tv": float((probs - p).abs().sum() / 2),
            }

        key = (depth, gate, tuple(mask.tolist()))
        row = {
            "id": qid,
            "depth": depth,
            "gate": gate,
            "action": action,
            "p": p.tolist(),
            "norm": x.norm().item(),
            "zero": alternative(torch.zeros_like(x)),
        }
        if key in self.previous:
            other, feature = self.previous[key]
            if qid != other:
                row["swap"] = dict(donor=other, **alternative(feature))
        self.previous[key] = qid, x
        self.rows.append(row)

    def summary(self):
        def group(rows):
            result = {"decisions": len(rows), "actions": dict(Counter(r["action"] for r in rows))}
            for name in ("zero", "swap"):
                tests = [r[name] for r in rows if name in r]
                if tests:
                    result[name] = {
                        "n": len(tests),
                        "agreement": mean(t["same"] for t in tests),
                        "mean_tv": mean(t["tv"] for t in tests),
                    }
            return result

        return {"all": group(self.rows), "root": group([r for r in self.rows if not r["depth"]])}
