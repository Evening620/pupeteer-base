"""Paired AIME25 outcomes and actual inference costs for the three frozen routers."""

from itertools import combinations
from statistics import mean

from comparison.__main__ import paired, write


def report(run, results, reference=None):
    output = {"reference": str(reference or run), "methods": {}, "paired": {}}
    for name, rows in results.items():
        summary = {
            "correct": sum(r["ok"] for r in rows),
            "n": len(rows),
            "accuracy": mean(r["ok"] for r in rows),
            "any_correct": sum(r["any_correct"] for r in rows),
            "mean_calls": mean(r["usage"]["calls"] for r in rows),
            "mean_agent_tokens": mean(r["agent_tokens"] for r in rows),
            "mean_encoder_tokens": mean(r["usage"]["encoder_tokens"] for r in rows),
            "mean_leaves": mean(len(r["leaves"]) for r in rows),
            "mean_seconds": mean(r["seconds"] for r in rows),
            "max_calls": max(r["usage"]["calls"] for r in rows),
            "tools": {},
        }
        for action in ("run_python", "read_file"):
            edges = [e for r in rows for e in r["edges"] if e["action"] == action]
            summary["tools"][action] = {
                "actions": len(edges),
                "success": sum(e["success"] == "Success" for e in edges),
            }
        if "valid_votes" in rows[0]:
            summary.update(
                mean_valid_votes=mean(r["valid_votes"] for r in rows),
                mean_unused_calls=mean(r["unused_calls"] for r in rows),
                no_candidate=sum(r["routing"]["no_candidate"] for r in rows),
                budget_votes=sum(r["routing"]["budget_votes"] for r in rows),
                all_abstain=sum(not r["valid_votes"] for r in rows),
                repeated_siblings=sum(r["routing"]["repeated_siblings"] for r in rows),
            )
        for key in (
            "completion",
            "prompt",
            "encoder_calls",
            "tool_executions",
            "truncated",
        ):
            summary["mean_" + key] = mean(r["usage"].get(key, 0) for r in rows)
        output["methods"][name] = summary
        print(
            f"[AIME25] {name} {summary['correct']}/{summary['n']} "
            f"accuracy={summary['accuracy']:.2%} calls={summary['mean_calls']:.2f} "
            f"tokens={summary['mean_agent_tokens']:.1f} leaves={summary['mean_leaves']:.2f}"
        )
    for a, b in combinations(results, 2):
        left, right = results[a], results[b]
        pair = paired(left, right)
        pair["cost_by_id"] = {
            r["id"]: {
                "calls_delta": r["usage"]["calls"] - l["usage"]["calls"],
                "agent_tokens_delta": r["agent_tokens"] - l["agent_tokens"],
            }
            for l, r in zip(left, right, strict=True)
        }
        pair["mean_calls_delta"] = mean(
            x["calls_delta"] for x in pair["cost_by_id"].values()
        )
        pair["mean_agent_tokens_delta"] = mean(
            x["agent_tokens_delta"] for x in pair["cost_by_id"].values()
        )
        output["paired"][f"{b}_minus_{a}"] = pair
    write(run / "comparison.json", output)
    print(f"[三组对比] {run}/comparison.json")
