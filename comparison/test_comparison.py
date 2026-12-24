import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pilot.runtime import SKYWORK

from .__main__ import Config, experiment, method_config, paired, phase
from .agents import ACTIONS, ONLINE, Branch, OfflineBackend, run_tool
from .data import correct, datasets
from .rollout import (
    METHODS,
    Step,
    auxiliary,
    credit,
    entropy,
    network,
    rollout,
    run_question,
    width,
)
from .routing import routing_stats
from .status import display


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.cfg = Config()
        self.backend = OfflineBackend(mock=True, workers=2)
        self.net = network(self.backend.dim, 7)

    def test_identical_init_and_stabilization(self):
        x = torch.randn(3, self.backend.dim) * 3 + 7
        self.assertEqual(len(METHODS), 4)
        for method in METHODS:
            cfg = method_config(self.cfg, method)
            net = network(self.backend.dim, cfg.seed, method)
            self.assertEqual(list(net.state_dict()), list(self.net.state_dict()))
            for key, tensor in net.state_dict().items():
                torch.testing.assert_close(
                    tensor, self.net.state_dict()[key], rtol=0, atol=0
                )
            if method.endswith("_stable"):
                self.assertEqual((cfg.lr, cfg.entropy), (1e-5, 0.05))
                torch.testing.assert_close(
                    net(x),
                    self.net(torch.nn.functional.layer_norm(x, (self.backend.dim,))),
                )
            else:
                self.assertEqual((cfg.lr, cfg.entropy), (1e-4, 0.01))
                torch.testing.assert_close(net(x), self.net(x))

    def test_repeated_reasoning_and_identical_siblings(self):
        # A single action can occupy every leaf of a wide tree.
        for method in METHODS:
            net = network(self.backend.dim, 7, method)
            with torch.no_grad():
                net.fc4.weight.zero_()
                net.fc4.bias.zero_()
                net.fc4.bias[ACTIONS.index("reasoning")] = 40
            row = {"id": "fake", "problem": "1 + 2", "answer": "3"}
            result = run_question(net, None, self.backend, row, method, self.cfg, False)
            stats = routing_stats([result] * 5)
            self.assertEqual(stats["unique_paths"], 1)
            self.assertEqual(stats["dominant_path_share"], 1)
            self.assertEqual(stats["agent_shares"]["reasoning"], 1)
            self.assertEqual(
                stats["agent_counts"]["reasoning"], 5 * result["usage"]["calls"]
            )
            self.assertLess(stats["mean_entropy"], 1e-6)
            self.assertGreater(stats["root_pmax"], 0.999)
            self.assertEqual(stats["same_action_forks"], stats["forks"])
            if method.startswith("puppeteer"):
                self.assertEqual(stats["leaves"], 5)
                self.assertEqual(stats["forks"], 0)
            else:
                self.assertGreater(stats["forks"], 0)
                self.assertGreater(stats["leaves"], 5)

    def test_four_arm_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            experiment(run, replace(self.cfg, budget=6), "mock")
            with redirect_stdout(io.StringIO()) as status:
                display(run)
            for name in METHODS:
                self.assertIn(name, status.getvalue())
            config = json.loads((run / "config.json").read_text())
            self.assertFalse(config["memory"])
            self.assertEqual(set(config["methods"]), set(METHODS))
            report = json.loads((run / "comparison.json").read_text())
            self.assertEqual(len(report["aime25"]["comparisons"]), 4)
            with (run / "comparison.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            for method in METHODS:
                for phase_name, n in (("train", 10), ("aime25", 4)):
                    stage = report[phase_name][method]
                    self.assertEqual(stage["n"], n)
                    with (run / method / f"{phase_name}-routing.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual(
                        [r["id"] for r in rows],
                        [q[0] for q in config["splits"][phase_name]],
                    )
                    self.assertEqual(len(rows), n)
                    self.assertEqual(int(rows[-1]["window_n"]), min(5, n))
                    self.assertEqual(
                        float(rows[-1]["last5_mean_entropy"]),
                        stage["last5_routing"]["mean_entropy"],
                    )
                    self.assertEqual(
                        sum(stage["routing"]["agent_counts"].values()),
                        stage["usage"]["calls"],
                    )
                    self.assertAlmostEqual(
                        sum(stage["routing"]["agent_shares"].values()), 1.0
                    )
                    self.assertEqual(
                        sum(stage["routing"]["path_counts"].values()),
                        stage["routing"]["leaves"],
                    )

    def test_splits(self):
        train, test = datasets(2025)
        self.assertEqual((len(train), len(test)), (30, 30))
        self.assertEqual(train, datasets(2025)[0])
        self.assertEqual(
            {r["id"] for r in train},
            {f"aime24-{paper}-{n:02d}" for paper in ("I", "II") for n in range(1, 16)},
        )
        self.assertEqual({r["id"] for r in test}, {f"aime25-{i}" for i in range(30)})
        self.assertEqual({r["id"]: r["answer"] for r in train}["aime24-I-01"], "204")
        shuffled, other_test = datasets(1)
        self.assertNotEqual(train, shuffled)
        self.assertCountEqual(train, shuffled)
        self.assertEqual(test, other_test)
        self.assertEqual(len({r["hash"] for r in train + test}), 60)
        self.assertTrue(all(correct(r["answer"], r["answer"]) for r in train + test))

    def test_grading(self):
        self.assertTrue(correct("003", "3"))
        self.assertTrue(correct("000", "0"))
        for value in ("3.0", "1000", "-1", "", "3/1", "0003"):
            self.assertFalse(correct(value, "3"))
        self.assertFalse(correct("", "0"))

    def test_training_uses_aime_rules(self):
        row = {"id": "aime24-I-01", "problem": "1 + 2", "answer": "3"}

        def call(state, role, rng):
            self.assertTrue(state.aime)
            self.assertIn("999", state.context())
            self.backend.usage.update(calls=1, completion=1)
            return state.after(role, r"\boxed{3.0}"), 1

        optimizer = torch.optim.Adam(self.net.parameters())
        with patch.object(self.backend, "call", side_effect=call):
            record = run_question(
                self.net,
                optimizer,
                self.backend,
                row,
                "tree_grpo",
                replace(self.cfg, budget=3),
                True,
            )
        self.assertEqual(record["prediction"], "")
        self.assertFalse(record["any_correct"])

    def test_tool_isolation(self):
        s = Branch("1 + 2")
        self.assertEqual(len(ACTIONS), 14)
        self.assertEqual(run_tool("read_file", "problem.txt", s), (True, s.problem))
        self.assertFalse(run_tool("read_file", "../pilot/data/aime25.jsonl", s)[0])
        self.assertFalse(run_tool("run_python", "print(open('README.md'))", s)[0])
        self.assertEqual(
            run_tool("run_python", "import math\nprint(math.factorial(5))", s),
            (True, "120"),
        )
        self.assertFalse(run_tool("run_python", "print(1/0)", s)[0])
        nxt, _ = self.backend.call(s, "run_python", 42)
        self.assertIn("3", run_tool("read_file", "python.txt", nxt)[1])
        self.assertFalse(run_tool("read_file", "python.txt", s)[0])

    def test_entropy(self):
        self.assertAlmostEqual(entropy(torch.tensor([0.5, 0.5, 0.0])), 1.0)
        self.assertEqual(
            [width(h, self.cfg) for h in [0.0, self.cfg.low, self.cfg.high, 1.0]],
            [2, 3, 4, 4],
        )

    def test_topology_and_credit(self):
        # Unequal subtrees. Root A -> (1, (0,0)), root B -> (1).
        def edge(parent, root, p):
            return Step(parent, None, None, None, 0, p, 0, root=root)

        edges = [
            edge(-1, 0, 0.6),
            edge(-1, 1, 0.2),
            edge(0, 0, 0.4),
            edge(0, 0, 0.6),
            edge(1, 1, 0.1),
            edge(3, 0, 0.4),
            edge(3, 0, 0.6),
        ]
        leaves = [
            {"path": p, "reward": v}
            for p, v in [([0, 2], 1), ([1, 4], 1), ([0, 3, 5], 0), ([0, 3, 6], 0)]
        ]
        credit(edges, leaves, "tree_grpo")
        self.assertEqual(edges[0].value, 0.5)
        self.assertAlmostEqual(edges[0].baseline, 0.625)
        self.assertEqual(edges[2].baseline, 0)
        self.assertEqual(edges[3].baseline, 1)
        self.assertEqual(edges[4].baseline, 0.5)
        self.assertEqual(sum(edges[l["path"][-1]].weight for l in leaves), 1)
        self.assertGreater(edges[4].advantage, 0)

    def test_bonuses(self):
        def event(s, a, t):
            return auxiliary(
                SimpleNamespace(state=s, role=a), s.after(a, t), "3", self.cfg
            )

        s = Branch("1 + 2")
        wrong = s.after("reasoning", r"\boxed{4}")
        right = s.after("reasoning", r"\boxed{3}")
        self.assertEqual(event(wrong, "critique", "FAIL: 1+2=3"), ("detected", 0.1))
        self.assertEqual(event(right, "critique", "FAIL: 1+2=4"), ("", 0))
        self.assertEqual(
            event(s.after("reasoning", "incomplete"), "modify", r"\boxed{3}"),
            ("reformatted", 0.05),
        )
        self.assertEqual(
            event(wrong.after("critique", "FAIL"), "modify", r"\boxed{3}"),
            ("corrected", 0.2),
        )
        self.assertEqual(event(wrong, "modify", r"\boxed{5}"), ("", 0))
        self.assertEqual(event(s, "reasoning", r"\boxed{3}"), ("", 0))

    def test_hard_cap(self):
        for method in METHODS:
            net = network(self.backend.dim, self.cfg.seed, method)
            for budget in range(2, 33):
                cfg = replace(self.cfg, budget=budget, depth=8)
                edges, leaves, _states, decisions, usage = rollout(
                    net, self.backend, "1 + 2", method, budget, cfg
                )
                self.assertLessEqual(usage["calls"], budget)
                self.assertEqual(
                    usage["calls"], sum(e.role != "terminate" for e in edges)
                )
                self.assertEqual(
                    usage["tool_calls"],
                    sum(e.role in ("read_file", "run_python") for e in edges),
                )
                self.assertEqual(
                    sum(e.tokens for e in edges), usage["prompt"] + usage["completion"]
                )
                self.assertEqual(len(decisions), usage["encoder_calls"])
                self.assertEqual(
                    {i for l in leaves for i in l["path"]}, set(range(len(edges)))
                )
                self.assertFalse(ONLINE.intersection(e.role for e in edges))
                if METHODS[method][0] == "tree_grpo":
                    self.assertGreaterEqual(decisions[0]["actual"], 2)
                    self.assertTrue(
                        all(1 <= d["actual"] <= d["wanted"] <= 4 for d in decisions)
                    )
                else:
                    self.assertLessEqual(len(leaves), 6)

    def test_freeze_and_label_blindness(self):
        for method in METHODS:
            self.net = network(self.backend.dim, self.cfg.seed, method)
            row = {"id": "fake", "problem": "1 + 2", "answer": "3"}
            saved = [p.clone() for p in self.net.parameters()]
            a = run_question(self.net, None, self.backend, row, method, self.cfg, False)
            b = run_question(
                self.net,
                None,
                self.backend,
                {**row, "answer": "42"},
                method,
                self.cfg,
                False,
            )
            for k in ("decisions", "edges", "prediction"):
                self.assertEqual(a[k], b[k])
            self.assertTrue(
                all(torch.equal(p, t) for p, t in zip(self.net.parameters(), saved))
            )

    def test_resume_training(self):
        rows = [
            {"id": str(i), "problem": f"{i} + 2", "answer": str(i + 2)}
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for method in METHODS:
                args = (folder / method, method, self.backend, self.cfg)
                phase(*args, rows[:1], True)
                phase(*args, rows, True)
                phase(folder / "other" / method, *args[1:], rows, True)

                def load(base, method=method):
                    return torch.load(base / method / "router.pt", weights_only=True)

                left, right = load(folder), load(folder / "other")
                self.assertTrue(all(torch.equal(left[k], right[k]) for k in left))
                self.assertFalse(torch.equal(left["fc4.weight"], self.net.fc4.weight))
                before = self.backend.usage.copy()
                phase(*args, rows, True)
                self.assertEqual(self.backend.usage, before)

    def test_vllm_contract(self):
        with patch.dict(os.environ, {"EMBED_MODEL": SKYWORK, "EMBED_DIM": "4096"}):
            b = OfflineBackend()
        s = Branch("Compute 1 + 2.", True)
        with patch.object(
            b,
            "post",
            return_value={
                "data": [{"embedding": [2.0] * 4096}],
                "usage": {"prompt_tokens": 5},
            },
        ) as post:
            self.assertEqual(b.encode(s).shape, (4096,))
            self.assertFalse(post.call_args.args[1]["normalize"])
        with patch.object(
            b,
            "post",
            return_value={
                "choices": [{"message": {"content": "print(1+2)"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        ) as post:
            nxt, tokens = b.call(s, "run_python", 42)
            self.assertEqual(tokens, 14)
            self.assertIn("[tool ok]", nxt.context())
            post.assert_called_once()
            self.assertNotIn("answer_key", json.dumps(post.call_args.args))

    def test_paired(self):
        def rows(values):
            return [{"ok": v, "id": i, "agent_tokens": 2} for i, v in enumerate(values)]

        result = paired(rows([0, 0, 0, 1]), rows([1, 1, 1, 1]))
        self.assertEqual(result["exact_mcnemar_p"], 0.25)
        self.assertEqual(result["accuracy_delta"], 0.75)
