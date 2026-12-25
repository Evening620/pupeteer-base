import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from aligned.agents import Ledger
from comparison.agents import ACTIONS, ONLINE
from pilot.sampling import masked

from .__main__ import METHOD, THRESHOLDS, experiment, phase
from .agents import Backend, execute
from .rollout import METHODS, POOL, Config, draw, run_question
from .router import (
    FEATURES,
    PathState,
    Router,
    encode_node,
    path_text,
)


class StructuredTest(unittest.TestCase):
    def setUp(self):
        self.backend = Backend(mock=True)
        self.net = Router(32, 7)
        self.state = PathState("secret question", aime=True)
        self.row = {"id": "1", "problem": "1+6", "answer": "7"}

    def test_separate_channels(self):
        q = torch.ones(32)
        features = self.state.structure(5, 32, 32, 1, False)
        self.assertEqual(tuple(features), FEATURES)
        root = encode_node(self.backend, q, self.state, features)
        self.assertFalse(root[32:64].any())
        node = self.state.after("reasoning", r"first \boxed{0}").after(
            "critique", "FAIL: second"
        )
        features = node.structure(5, 32, 20, 3, False)
        self.assertEqual(features["failed"], 1)
        self.assertEqual(features["can_submit"], 0)
        self.assertEqual(features["last_critique"], 1)
        with patch.object(self.backend, "encode", wraps=self.backend.encode) as spy:
            child = encode_node(self.backend, q, node, features)
            text = spy.call_args.args[0].context()
            self.assertNotIn("secret", text)
            self.assertLess(text.index("first"), text.index("second"))
        self.assertTrue(torch.equal(child[:32], q))
        self.assertTrue(child[32:64].any())
        self.assertFalse(torch.equal(child[64:], root[64:]))
        sample = torch.stack([root, child]).requires_grad_()
        self.net(sample)[:, 0].sum().backward()
        for channel in sample.grad[1].split([32, 32, len(FEATURES)]):
            self.assertGreater(float(channel.norm()), 0)

    def test_long_history(self):
        text, trimmed = path_text(
            [
                ("reasoning", "a" * 3000 + "first"),
                ("critique", "FAIL"),
                ("modify", "界" * 600 + "last"),
            ],
            300,
        )
        self.assertTrue(trimmed)
        self.assertLessEqual(len(text.encode()), 300)
        self.assertLess(text.index("first"), text.index("FAIL"))
        self.assertTrue(text.endswith("last"))

    def test_width_conditional_and_reuse(self):
        mask = torch.tensor([a in self.state.legal() for a in ACTIONS])
        x = torch.randn(1, 64 + len(FEATURES))
        p = masked(self.net, x, mask)[0].detach()
        for h, k in ((0.79999, 2), (0.8, 3), (0.89999, 3), (0.9, 4), (1.0, 4)):
            wanted, group = draw(p, mask, 42, False, 3, h, THRESHOLDS)
            self.assertEqual(wanted, k)
            self.assertEqual(len({a for a, _, _ in group}), k)
            previous = []
            for a, m, prob in group:
                self.assertFalse(m[previous].any())
                self.assertAlmostEqual(
                    float(masked(self.net, x, m)[0, a].detach()), prob, places=6
                )
                previous.append(a)
        self.assertIn("reasoning", self.state.after("reasoning", r"\boxed{1}").legal())
        self.assertIn("run_python", self.state.after("run_python", "print(7)").legal())
        self.assertEqual(len(draw(p, mask, 42, False, 0, 0.9, THRESHOLDS)[1]), 1)

    def scripted(self, role, outputs, budget=3, state=None):
        ledger = Ledger(self.backend, budget, 7, POOL)
        with patch.object(
            self.backend, "generate", side_effect=[(s, 2, 3, False) for s in outputs]
        ):
            nxt, _, ok, cost = execute(ledger, state or self.state, role)
        self.assertEqual(cost, len(ledger.calls) * 5)
        return nxt, ok, [c["kind"] for c in ledger.calls]

    def test_sandbox_repair_interpretation(self):
        state, ok, kinds = self.scripted(
            "run_python",
            [
                "print(1/0)",
                "from fractions import Fraction\nFraction(6,3)",
                r"\boxed{000}",
            ],
        )
        self.assertTrue(ok)
        self.assertEqual(state.python_result, "2")
        self.assertEqual(state.submission, "0")
        self.assertEqual(kinds, ["tool_parameter", "repair_python", "tool_answer"])
        state, ok, kinds = self.scripted(
            "read_file", ['{"parameter":"python.txt"}', "no answer"], 2, state
        )
        self.assertTrue(ok)
        self.assertIn("[tool ok]\n2", state.history[-1][1])
        self.assertTrue(state.malformed)
        self.assertEqual(state.submission, "0")

    def test_invalid_and_empty(self):
        state, ok, kinds = self.scripted("read_file", ["/etc/passwd"], 2)
        self.assertFalse(ok)
        self.assertEqual(kinds, ["tool_parameter"])
        self.assertEqual(state.submission, "")
        state, ok, kinds = self.scripted("run_python", ["print(7)", "no answer"], 2)
        self.assertTrue(ok)
        self.assertEqual(state.submission, "")
        rejected = self.state.after("reasoning", r"\boxed{1}").after("critique", "FAIL")
        state, _, _ = self.scripted("modify", ["missing format"], 1, rejected)
        self.assertFalse(state.submission)
        with patch.object(self.backend, "generate", return_value=("", 1, 1, True)):
            r = run_question(
                self.net,
                None,
                self.backend,
                self.row,
                METHODS[1],
                Config(),
                THRESHOLDS,
            )
        self.assertEqual(r["prediction"], "")
        self.assertEqual(r["valid_votes"], 0)
        self.assertEqual(r["usage"]["calls"], r["usage"]["truncated"])

    def test_both_arms_budget_and_no_label_leakage(self):
        for method in METHODS:
            for budget in (3, 8, 16, 32):
                cfg = Config(budget=budget)
                one, two = [
                    run_question(
                        self.net,
                        None,
                        self.backend,
                        {**self.row, "answer": label},
                        method,
                        cfg,
                        THRESHOLDS,
                    )
                    for label in ("0", "7")
                ]
                self.assertEqual(one["decisions"], two["decisions"])
                self.assertEqual(one["generations"], two["generations"])
                self.assertEqual(one["usage"]["encoder_calls"], len(one["decisions"]))
                self.assertLessEqual(one["usage"]["calls"], budget)
                ids = [i for e in one["edges"] for i in e["call_ids"]]
                self.assertEqual(ids, list(range(len(one["generations"]))))
                self.assertEqual(one["routing"]["repeated_siblings"], 0)
                self.assertFalse(ONLINE.intersection(e["action"] for e in one["edges"]))

    def test_calibration_resume_and_freeze(self):
        cfg = Config()
        rows = [{**self.row, "id": str(i), "problem": f"{i}+2"} for i in range(6)]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            phase(folder, self.backend, cfg, rows[:3], True)
            train = phase(folder, self.backend, cfg, rows[:4], True)
            expected = {"low": 0.8, "high": 0.9}
            test = phase(folder, self.backend, cfg, rows[4:], False)
            for r in train + test:
                for d in r["decisions"]:
                    self.assertEqual(d["thresholds"], expected)
                    self.assertEqual(
                        d["wanted"],
                        2 + sum(d["entropy"] >= v for v in expected.values()),
                    )
            for r in test:
                self.assertNotIn("loss", r)
            with patch.object(self.backend, "generate", side_effect=AssertionError):
                self.assertEqual(
                    test, phase(folder, self.backend, cfg, rows[4:], False)
                )

    def test_tree_only(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            experiment(root, "mock", Config())
            self.assertEqual(
                json.loads((root / "config.json").read_text())["methods"], ["tree_grpo"]
            )
            self.assertEqual(
                json.loads((root / METHOD / "thresholds.json").read_text()), THRESHOLDS
            )
            self.assertTrue((root / METHOD / "aime25.json").is_file())
            self.assertFalse((root / "puppeteer_budget").exists())
            self.assertFalse((root / "paired.json").exists())
