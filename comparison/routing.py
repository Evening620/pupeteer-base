"""Summarize logged decisions without replaying the policy or calling either model."""

import csv
from collections import Counter
from statistics import mean

from pilot.runtime import STOP

from .agents import ACTIONS, ONLINE

AGENTS = tuple(a for a in ACTIONS if a not in ONLINE and a != STOP)
WINDOW = 5


def routing_stats(rows):
    # A parent distribution counts once even when it produced several sampled edges.
    decisions = [d for r in rows for d in r["decisions"]]
    roots = [d for d in decisions if d["parent"] == -1]
    forks = [d for d in decisions if d["actual"] > 1]
    selected = Counter(e["action"] for r in rows for e in r["edges"])
    agents = {a: selected[a] for a in AGENTS}
    calls = sum(agents.values())
    paths = Counter(
        " -> ".join(r["edges"][i]["action"] for i in leaf["path"])
        for r in rows
        for leaf in r["leaves"]
    )
    top_path, frequency = paths.most_common(1)[0]
    leaves = sum(paths.values())
    return {
        "decisions": len(decisions),
        "mean_entropy": mean(d["entropy"] for d in decisions),
        "mean_pmax": mean(d["pmax"] for d in decisions),
        "root_entropy": mean(d["entropy"] for d in roots),
        "root_pmax": mean(d["pmax"] for d in roots),
        "root_top_actions": dict(Counter(d["top_action"] for d in roots)),
        "root_selected": dict(Counter(a for d in roots for a in d["selected"])),
        "agent_counts": agents,
        "agent_shares": {a: n / max(1, calls) for a, n in agents.items()},
        "dominant_agent": max(agents, key=agents.get) if calls else "",
        "dominant_agent_share": max(agents.values()) / max(1, calls),
        "terminations": selected[STOP],
        "leaves": leaves,
        "unique_paths": len(paths),
        "unique_path_ratio": len(paths) / leaves,
        "dominant_path": top_path,
        "dominant_path_share": frequency / leaves,
        "path_counts": dict(paths),
        "forks": len(forks),
        "same_action_forks": sum(len(set(d["selected"])) == 1 for d in forks),
    }


def flat_metrics(stats):
    return {
        **{k: v for k, v in stats.items() if not isinstance(v, dict)},
        **{"count_" + a: n for a, n in stats["agent_counts"].items()},
        **{"share_" + a: v for a, v in stats["agent_shares"].items()},
    }


def csv_row(method, split, index, record, window):
    root = record["decisions"][0]
    return {
        "method": method,
        "split": split,
        "step": index,
        "id": record["id"],
        "ok": record["ok"],
        "calls": record["usage"]["calls"],
        "agent_tokens": record["agent_tokens"],
        "grad_norm": record.get("grad_norm", ""),
        "root_top_action": root["top_action"],
        "root_selected": " | ".join(root["selected"]),
        **flat_metrics(record["routing"]),
        "window_n": min(index, WINDOW),
        **{
            "last5_" + k: window[k]
            for k in (
                "root_entropy",
                "root_pmax",
                "mean_entropy",
                "mean_pmax",
                "dominant_agent",
                "dominant_agent_share",
                "unique_paths",
                "dominant_path",
                "dominant_path_share",
            )
        },
    }


def write_csv(path, rows):
    # Rebuild from committed question logs on resume, so a crash cannot duplicate a row.
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
