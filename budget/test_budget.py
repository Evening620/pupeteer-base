import fcntl
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from aligned import __main__ as aligned
from aligned import rollout
from aligned.agents import LocalBackend
from pilot import dual
from puppeteer.inference.policy.REINFORCE_continuous import ReinforcePolicy

from . import __main__ as entry
from .rollout import METHOD, BudgetRouter, run_question

ROW = {"id": "test", "hash": "0", "problem": "3+4", "answer": "7"}
CFG = aligned.Config(parallel=None)


class BudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budget_pair_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            cfg = aligned.Config()
            with patch.object(aligned, "phase", wraps=aligned.phase) as phases:
                aligned.experiment(run, "mock", cfg, budget_pair=True)
            methods = [METHOD, "tree_grpo"]
            self.assertEqual([c.args[1] for c in phases.call_args_list], methods * 2)
            self.assertEqual(
                [c.args[-1] for c in phases.call_args_list], [True, True, False, False]
            )
            self.assertFalse((run / "puppeteer").exists())
            config = json.loads((run / "config.json").read_text())
            self.assertEqual(config["methods"], methods)
            self.assertEqual(config["temperature"], 0.7)
            response = {
                "choices": [{"message": {"content": "7"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
            for phase_call in phases.call_args_list:
                backend = phase_call.args[2]
                with (
                    patch.object(backend, "mock", False),
                    patch.object(backend, "post", return_value=response) as post,
                ):
                    backend.generate("3+4", 7)
                self.assertEqual(post.call_args.args[1]["temperature"], 0.7)
            report = json.loads((run / "comparison.json").read_text())
            self.assertEqual(
                list(report["paired"]), ["tree_grpo_minus_puppeteer_budget"]
            )
            pair = json.loads((run / "paired.json").read_text())
            self.assertEqual((pair["reference"], pair["candidate"]), tuple(methods))
            self.assertEqual(set(pair["correct"]), set(methods))
            with patch.object(
                aligned, "run_question", side_effect=AssertionError("replayed")
            ):
                aligned.experiment(run, "mock", cfg, budget_pair=True)
            with self.assertRaises(SystemExit):
                aligned.experiment(run, "mock", cfg, all_methods=True)

    def test_three_arm_comparison_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            cfg = aligned.Config(budget=12)
            aligned.experiment(run, "mock", cfg, all_methods=True)
            config = json.loads((run / "config.json").read_text())
            self.assertFalse(config["memory"])
            self.assertEqual(config["tree_grpo"]["calibration"]["questions"], 30)
            self.assertTrue(
                config["tree_grpo"]["calibration"]["low"]
                < config["tree_grpo"]["calibration"]["high"]
            )
            report = json.loads((run / "comparison.json").read_text())
            self.assertEqual(len(report["paired"]), 3)
            self.assertEqual(set(report["methods"]), {"puppeteer", METHOD, "tree_grpo"})
            for name, stats in report["methods"].items():
                self.assertEqual(stats["repeated_siblings"], 0)
                self.assertLessEqual(stats["max_calls"], 12)
                self.assertEqual(stats["mean_calls"] + stats["mean_unused_calls"], 12)
                for p in run.glob(name + "/aime25/*.json"):
                    r = json.loads(p.read_text())
                    self.assertNotIn("", r["vote_counts"])
                    self.assertEqual(r["valid_votes"], sum(r["vote_counts"].values()))
                    for leaf in r["leaves"]:
                        if not leaf["candidates"]:
                            self.assertIsNone(leaf["aggregate_call"])
                            self.assertEqual(leaf["answer"], "")
            with patch.object(
                aligned, "run_question", side_effect=AssertionError("replayed")
            ):
                aligned.experiment(run, "mock", cfg, all_methods=True)
            with self.assertRaises(SystemExit):
                aligned.experiment(
                    run, "mock", replace(cfg, budget=16), all_methods=True
                )

    def test_tools_always_have_interpretation_even_at_limit(self):
        for n in (3, 4, 5, 8, 16, 24, 32):
            cfg = replace(CFG, budget=n)
            router = BudgetRouter(LocalBackend(mock=True), cfg, False)
            ids = [
                router.pool.actions.index(a)
                for a in ("run_python", "read_file", "reasoning")
            ]
            with patch.object(
                router, "select_agents_by_threshold", return_value=torch.tensor([ids])
            ):
                row = run_question(router, ROW, cfg)
            self.assertLessEqual(row["usage"]["calls"], n)
            for edge in row["edges"]:
                if edge["action"] in ("run_python", "read_file"):
                    self.assertEqual(edge["success"], "Success")
                    kinds = [row["generations"][i]["kind"] for i in edge["call_ids"]]
                    self.assertEqual(kinds, ["tool_parameter", "tool_answer"])

    def test_real_policy_and_no_global_cap(self):
        for name in (
            "forward",
            "select_agents_by_threshold",
            "logarithmic_cost",
            "finalize_task",
            "update",
            "calculate_returns",
        ):
            self.assertIs(getattr(BudgetRouter, name), getattr(ReinforcePolicy, name))
        for web in (False, True):
            cfg = replace(CFG, web=web)
            router = BudgetRouter(LocalBackend(mock=True), cfg, True)
            largest = 0
            for i in range(6):
                row = run_question(router, {**ROW, "hash": str(i)}, cfg)
                largest = max(largest, len(row["leaves"]))
                self.assertLessEqual(row["usage"]["calls"], 32)
                self.assertEqual(
                    row["usage"]["encoder_calls"],
                    len(row["decisions"]) + len(row["leaves"]),
                )
                self.assertEqual(len(row["generations"]), row["usage"]["calls"])
                self.assertEqual(
                    row["agent_tokens"],
                    sum(g["prompt"] + g["completion"] for g in row["generations"]),
                )
                for d in row["decisions"]:
                    self.assertLessEqual(d["wanted"], 3)
                    self.assertEqual(d["selected"], d["sampled"][: d["actual"]])
                    self.assertEqual(len(set(d["sampled"])), d["wanted"])
                for leaf in row["leaves"]:
                    path = [row["edges"][j]["agent"] for j in leaf["path"]]
                    self.assertLessEqual(len(path), 4)
                    if path[-1] != "TerminatorAgent":
                        path.append("TerminatorAgent")
                    self.assertEqual(path, leaf["policy_actions"])
                    self.assertEqual(leaf["reward"], 2 * leaf["ok"] - 1)
            self.assertGreater(largest, 3)

    def test_identical_scheduling_to_tree(self):
        # Hold candidate lists fixed. Check the full sequence, including the
        # order in which siblings are granted scarce slots, tools and STOP.
        for budget in (8, 16, 24, 32):
            for names in (
                ("planning", "question", "reasoning"),
                ("run_python", "terminate", "read_file"),
            ):
                cfg = replace(CFG, budget=budget)
                tree = rollout.Router(LocalBackend(mock=True), cfg, False)
                base = BudgetRouter(LocalBackend(mock=True), cfg, False)
                choices = [base.pool.actions.index(name) for name in names]

                def draws(p, k, choices=choices):
                    return choices[:k], [
                        (torch.ones_like(p, dtype=torch.bool), float(p[i]))
                        for i in choices[:k]
                    ]

                with (
                    patch.object(
                        base,
                        "select_agents_by_threshold",
                        return_value=torch.tensor([choices]),
                    ),
                    patch.object(rollout, "width", return_value=3),
                    patch.object(rollout, "tree_draws", side_effect=draws),
                ):
                    expected = rollout.run_question(tree, ROW, "tree_grpo", cfg)
                    actual = run_question(base, ROW, cfg)
                self.assertEqual(expected["generations"], actual["generations"])
                self.assertEqual(
                    [l["path"] for l in actual["leaves"]],
                    [l["path"] for l in expected["leaves"]],
                )
                for a, b in zip(
                    actual["decisions"], expected["decisions"], strict=True
                ):
                    for key in (
                        "parent",
                        "entropy",
                        "prob",
                        "depth",
                        "selected",
                        "actual",
                        "wanted",
                    ):
                        self.assertEqual(a[key], b[key])
                self.assertLessEqual(actual["usage"]["calls"], budget)

    def test_threshold_still_narrows_and_test_is_frozen(self):
        router = BudgetRouter(LocalBackend(mock=True), CFG, False)
        with torch.no_grad():
            for p in router.policy_network.parameters():
                p.zero_()
            router.policy_network.fc4.bias[router.pool.actions.index("reasoning")] = 4
        with patch.object(
            router.optimizer, "step", side_effect=AssertionError("update")
        ):
            row = run_question(router, ROW, CFG)
        self.assertEqual(len(row["leaves"]), 1)
        self.assertEqual(row["usage"]["calls"], 5)
        self.assertTrue(all(d["selected"] == ["reasoning"] for d in row["decisions"]))

    def test_read_only_reference_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp) / "trial"
            ref = Path(tmp) / "ref"
            run.mkdir()
            ref.mkdir()
            (ref / ".lock").touch()
            with self.assertRaises(SystemExit):
                entry.wait_for_reference(ref)
            aligned.experiment(ref, "mock", aligned.Config())

            def snapshot():
                return {p: p.stat().st_mtime_ns for p in ref.rglob("*")}

            before = snapshot()
            entry.experiment(run, "mock", CFG, True, ref)
            with patch.object(
                aligned, "run_question", side_effect=AssertionError("replay")
            ):
                entry.experiment(run, "mock", CFG, True, ref)
            self.assertEqual(before, snapshot())
            report = json.loads((run / "comparison.json").read_text())
            self.assertEqual(set(report["methods"]), {METHOD, "tree_grpo", "puppeteer"})
            self.assertEqual(len(report["paired"]), 3)
            with self.assertRaises(SystemExit):
                entry.experiment(run, "mock", replace(CFG, seed=17), True, ref)

    def test_legacy_wait_without_combining_scores(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run, ref = Path(tmp) / "budget", Path(tmp) / "legacy"
            run.mkdir()
            ref.mkdir()
            (ref / ".lock").touch()
            (ref / "paired.json").write_text("{}")
            (ref / "config.json").write_text('{"tree_grpo": {}}')
            with (
                patch.object(Path, "glob", return_value=[ref / ".lock"]),
                (ref / ".lock").open("a") as lock,
            ):
                fcntl.flock(lock, fcntl.LOCK_EX)
                (run / ".lock").touch()
                (run / "paired.json").touch()
                with self.assertRaisesRegex(SystemExit, "仍在运行"):
                    entry.wait_for_reference(run)
            trial = Path(tmp) / "trial"
            trial.mkdir()
            entry.experiment(trial, "mock", CFG, True, ref)
            self.assertTrue((trial / METHOD / "aime25.json").is_file())
            self.assertFalse((trial / "comparison.json").exists())
            with self.assertRaisesRegex(SystemExit, "aligned-v3"):
                entry.compare(trial, ref)

    def test_services(self):
        with patch.dict(os.environ, PUPPETEER_ALIGNED="0", PUPPETEER_BUDGET="0"):
            self.assertEqual(dual.port(0, "agent"), 8100)
            os.environ["PUPPETEER_ALIGNED"] = "1"
            self.assertEqual(dual.port(0, "agent"), 8200)
            os.environ["PUPPETEER_BUDGET"] = "1"
            self.assertEqual(dual.port(0, "agent"), 8300)
            self.assertEqual(
                dual.configuration(0, "2", "embed")[1]["SERVE_PORT"], "8301"
            )

    def test_wait_happens_before_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            ref = Path(tmp)
            (ref / ".lock").touch()
            with (
                patch.object(entry, "datasets", return_value=([], [])),
                patch.object(
                    entry, "service", side_effect=AssertionError("model request")
                ),
                patch.object(fcntl, "flock", side_effect=InterruptedError) as acquire,
            ):
                with self.assertRaises(InterruptedError):
                    entry.experiment(ref, "full", CFG, True, ref)
                self.assertEqual(acquire.call_args.args[1], fcntl.LOCK_SH)
