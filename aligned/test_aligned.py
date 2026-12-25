import io
import json
import math
import os
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from comparison.agents import ACTIONS, ONLINE
from comparison.rollout import width
from pilot import dual
from pilot.sampling import masked
from puppeteer.inference.policy.REINFORCE_continuous import ReinforcePolicy

from .__main__ import Config, experiment
from .agents import (
    Ledger,
    LocalAgent,
    LocalBackend,
    Pool,
    marked_number,
    new_problem,
    number,
    vote,
)
from .rollout import Router, auxiliary, run_question, tree_draws
from .tools import local_tool
from .web import web_tool

ROW = {"problem": "3+4", "id": "toy", "hash": "test", "answer": "7"}


def force(router, role):
    with torch.no_grad():
        for p in router.policy_network.parameters():
            p.zero_()
        router.policy_network.fc4.bias[router.pool.actions.index(role)] = 3


class Aligned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_source_and_pools(self):
        self.assertEqual(Pool(True).actions, ACTIONS)
        self.assertEqual(
            Pool(False).actions, tuple(a for a in ACTIONS if a not in ONLINE)
        )
        for name in [
            "forward",
            "update",
            "finalize_task",
            "select_agents_by_threshold",
            "logarithmic_cost",
        ]:
            self.assertIs(getattr(Router, name), getattr(ReinforcePolicy, name))
        cfg = Config(web=True)
        a = Router(LocalBackend(mock=True), cfg, True)
        b = Router(LocalBackend(mock=True), cfg, True)
        for x, y in zip(
            a.policy_network.parameters(), b.policy_network.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual([a.agent_reward_factor[i] for i in a.pool.web_ids], [-1.5] * 3)
        self.assertEqual(
            (a.gamma, a.learning_rate, a.max_path, a.max_num_agents),
            (0.99, 0.0001, 6, 3),
        )
        self.assertEqual(
            a.select_agents_by_threshold(torch.ones(1, 14) / 14).unique().numel(), 3
        )
        p = torch.tensor([[0.18] + [0.82 / 13] * 13])
        self.assertEqual(a.select_agents_by_threshold(p).tolist(), [[0]])

    def test_source_loss_and_cost(self):
        cfg = Config()
        net = Router(LocalBackend(mock=True), cfg, True)
        force(net, "reasoning")
        with patch(
            "torch.nn.utils.clip_grad_norm_", side_effect=AssertionError("clipped")
        ):
            r = run_question(net, {**ROW, "answer": "8"}, "puppeteer", cfg)
        self.assertEqual(len(r["leaves"]), 1)
        leaf = r["leaves"][0]
        self.assertEqual(len(leaf["policy_actions"]), 5)
        self.assertAlmostEqual(leaf["step_rewards"][-1], -1.05, places=6)
        self.assertAlmostEqual(
            leaf["step_rewards"][0],
            -0.1 * math.log2(1.2) * 8 * r["edges"][0]["tokens"] / 100000,
            places=6,
        )
        index = net.pool.actions.index("terminate")
        probs = [e["prob"] for e in r["edges"]] + [r["decisions"][0]["prob"][index]]
        expected = -sum(
            math.log(p) * g for p, g in zip(probs, leaf["returns"], strict=True)
        ) - sum(d["entropy_nats"] for d in r["decisions"])
        self.assertAlmostEqual(r["policy_loss"], expected, places=5)

    def test_root_termination_and_eval(self):
        cfg = Config(web=True)
        router = Router(LocalBackend(mock=True), cfg, False)
        force(router, "terminate")
        with patch.object(
            router.optimizer, "step", side_effect=AssertionError("training")
        ):
            result = run_question(router, ROW, "puppeteer", cfg)
        self.assertEqual(result["decisions"][0]["selected"], ["terminate"])
        self.assertEqual(result["usage"]["calls"], 1)
        self.assertEqual(result["generations"][0]["kind"], "aggregate")
        self.assertEqual(result["leaves"][0]["policy_actions"], ["TerminatorAgent"])

    def test_budget_and_execution(self):
        for web in [True, False]:
            cfg = Config(web=web)
            for method in ["tree_grpo", "puppeteer"]:
                router = Router(LocalBackend(mock=True), cfg, True)
                for j in range(5):
                    result = run_question(router, {**ROW, "hash": str(j)}, method, cfg)
                    self.assertLessEqual(result["usage"]["calls"], 32)
                    self.assertEqual(
                        result["agent_tokens"],
                        sum(
                            g["prompt"] + g["completion"] for g in result["generations"]
                        ),
                    )
                    self.assertEqual(
                        result["logical_tokens"],
                        sum(l["tokens"] for l in result["leaves"]),
                    )
                    ids = [i for e in result["edges"] for i in e["call_ids"]] + [
                        l["aggregate_call"] for l in result["leaves"]
                    ]
                    self.assertEqual(sorted(ids), list(range(result["usage"]["calls"])))
                    for d in result["decisions"]:
                        self.assertEqual(d["legal_count"], 14 if web else 11)
                        self.assertAlmostEqual(sum(d["prob"]), 1, places=5)
                        self.assertEqual(len(set(d["selected"])), d["actual"])
                        if method == "tree_grpo":
                            self.assertEqual(d["wanted"], width(d["entropy"], cfg))
                            mass = 1.0
                            for e in result["edges"]:
                                if e["parent"] == d["parent"]:
                                    self.assertAlmostEqual(
                                        e["draw_prob"], e["prob"] / mass, places=5
                                    )
                                    mass -= e["prob"]
                    for leaf in result["leaves"]:
                        self.assertLessEqual(len(leaf["path"]), 4)
                        if method == "puppeteer":
                            path = [result["edges"][i]["agent"] for i in leaf["path"]]
                            if path[-1] != "TerminatorAgent":
                                path.append("TerminatorAgent")
                            self.assertEqual(path, leaf["policy_actions"])
                            self.assertLessEqual(len(result["leaves"]), 3)

    def test_draw_conditionals(self):
        p = torch.tensor([0.5, 0.3, 0.2, 0.0])
        ids, draws = tree_draws(p, 4)
        self.assertEqual(set(ids), {0, 1, 2})
        self.assertEqual(len(ids), 3)
        for j, (idx, (mask, old)) in enumerate(zip(ids, draws, strict=True)):
            self.assertTrue(mask[idx])
            self.assertFalse(mask[ids[:j]].any())
            self.assertAlmostEqual(float(masked(lambda x: x, p, mask)[idx]) / old, 1.0)
        self.assertAlmostEqual(draws[-1][1], 1.0)
        self.assertEqual(
            [width(h, Config()) for h in (0.97999, 0.98, 0.99699, 0.997)], [2, 3, 3, 4]
        )

    def test_boxed_candidates_and_recovery(self):
        pool = Pool(False)
        backend = LocalBackend(mock=True)
        ledger = Ledger(backend, 32, 7, pool)
        info = new_problem("3+4")
        outputs = [
            r"First \boxed{2}, then \boxed{008}",
            r"FINAL ANSWER: \boxed{007}",
            r"\boxed{7}",
        ]
        with (
            patch.object(
                backend, "generate", side_effect=[(s, 10, 10, False) for s in outputs]
            ) as generate,
            redirect_stdout(io.StringIO()),
        ):
            LocalAgent(pool.actions.index("reasoning"), ledger).execute(info)
            old = deepcopy(info)
            LocalAgent(pool.actions.index("modify"), ledger).execute(info)
            self.assertEqual(info.answers, ["8", "7"])
            self.assertEqual(
                auxiliary("modify", old, info, outputs[1], "7", Config()),
                ("corrected", 0.2),
            )
            self.assertEqual(ledger.aggregate(info, "modify"), ("7", 20))
            self.assertIn("8", generate.call_args.args[0])
        self.assertEqual(marked_number(r"found \boxed{002} but FINAL ANSWER: 7"), "7")
        self.assertEqual(number("007"), "7")
        for invalid in ("some 123", r"\boxed{1234}", r"\boxed{9.5}", r"\boxed{99"):
            self.assertEqual(marked_number(invalid), "")

    def test_boxed_tool_answer(self):
        pool = Pool(False)
        backend = LocalBackend(mock=True)
        ledger = Ledger(backend, 32, 7, pool)
        info = new_problem("3+4")
        with (
            patch.object(
                backend,
                "generate",
                side_effect=[
                    ('{"parameter":"problem.txt"}', 5, 4, False),
                    (r"\boxed{007}", 8, 4, False),
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            action = LocalAgent(pool.actions.index("read_file"), ledger).execute(info)
        self.assertEqual(info.answers, ["7"])
        self.assertEqual(action.result["answer"], "7")

    def test_tool_pipeline(self):
        info = new_problem("3+4")
        pool = Pool(True)
        ledger = Ledger(LocalBackend(mock=True), 32, 7, pool)
        with redirect_stdout(io.StringIO()):
            action = LocalAgent(pool.actions.index("run_python"), ledger).execute(info)
        self.assertEqual(
            [c["kind"] for c in ledger.calls],
            ["tool_parameter", "format_python", "tool_answer"],
        )
        self.assertEqual(action.result["step_data"].strip(), "7")
        self.assertTrue(info.answers)
        self.assertFalse(local_tool("read_file", "../config/global.yaml", info)[0])
        self.assertEqual(local_tool("read_file", "problem.txt", info), (True, "3+4"))
        self.assertFalse(local_tool("run_python", "import socket", info)[0])
        self.assertEqual(vote(["7", "8", "8", "7"]), "8")

    def test_web_calls(self):
        usage = Counter()
        with (
            patch.dict(os.environ, TAVILY_API_KEY="dummy"),
            patch(
                "aligned.web.fetch", return_value=b'{"results":[{"content":"test"}]}'
            ) as fetch,
        ):
            for role, arg, endpoint in [
                ("search_bing", "mathematics", "search"),
                ("access_website", "https://example.com", "extract"),
            ]:
                self.assertTrue(web_tool(role, arg, usage)[0])
                req = fetch.call_args.args[0]
                self.assertEqual(req.full_url, "https://api.tavily.com/" + endpoint)
                self.assertNotIn("dummy", str(req.data))
                self.assertIn("basic", json.loads(req.data).values())
            self.assertFalse(web_tool("access_website", "file:///etc/passwd", usage)[0])
            self.assertEqual(fetch.call_count, 2)
        with patch(
            "aligned.web.fetch",
            return_value=b"<feed><entry><title>Paper</title></entry></feed>",
        ):
            self.assertIn("Paper", web_tool("search_arxiv", "math", usage)[1])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            experiment(run, "mock", Config(web=True))
            before = (run / "paired.json").read_bytes()
            with patch(
                "aligned.__main__.run_question", side_effect=AssertionError("replay")
            ):
                experiment(run, "mock", Config(web=True))
            self.assertEqual(before, (run / "paired.json").read_bytes())
            with self.assertRaises(SystemExit):
                experiment(run, "mock", Config())

    def test_service_isolation(self):
        for val, port in (("1", 8200), ("0", 8100)):
            with patch.dict(os.environ, PUPPETEER_ALIGNED=val):
                self.assertEqual(dual.port(0, "agent"), port)
                self.assertEqual(
                    dual.configuration(0, "1", "embed")[1]["SERVE_PORT"], str(port + 1)
                )
