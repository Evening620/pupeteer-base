import os
import subprocess
import sys
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .data import BASE, boxed, grade, read
from .dual import check_endpoints, configuration, devices, endpoints
from .memory import fragments, register, run_path, validate_one
from .merge import merge
from .report import EVAL, compare
from .runtime import Backend, State
from .sampling import network, sample, update


class Tests(unittest.TestCase):
    def test_prepare_imports(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, pilot.__main__, pyarrow.parquet; "
                    "assert not {'torch', 'pilot.memory', 'scipy.stats'} & sys.modules.keys()"
                ),
            ],
            check=True,
        )

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.b = Backend(True)
        self.net = network(self.b, 7)
        self.cfg = SimpleNamespace(
            depth=5, width=4, penalty=0.1, scale=24000, entropy=0.01, epochs=2, min_pairs=3
        )
        self.row = {"id": "test", "problem": "1 + 2", "answer": "3"}

    def test_box(self):
        self.assertEqual(boxed(r"\boxed{1} then \boxed{\frac{a}{b}}"), r"\frac{a}{b}")
        self.assertEqual(boxed(r"attempt 5 \boxed{4"), "")
        self.assertTrue(grade("003", "3", True))
        self.assertFalse(grade("3.0", "3", True))
        self.assertFalse(grade("", "0"))
        self.assertTrue(grade("0.5", r"\frac{1}{2}"))
        self.assertFalse(grade("2", "3"))

    @unittest.skipUnless((BASE / "data/manifest.json").exists(), "run prepare for real data test")
    def test_splits(self):
        seen = set()
        for k, n in (
            ("math500", 500),
            ("aime25", 30),
            ("dev", 500),
            ("validate", 500),
            ("train", 6494),
        ):
            rows = read(BASE / "data" / f"{k}.jsonl")
            self.assertEqual(len(rows), n)
            for row in rows:
                self.assertNotIn(row["hash"], seen)
                seen.add(row["hash"])
                self.assertTrue(row["answer"])
                if k == "aime25":
                    self.assertTrue(grade(row["answer"], row["answer"], True))

    def test_repairs_are_local(self):
        s = State("1 + 2").after("reasoning", r"\boxed{4}")
        f = s.after("critique", "FAIL: arithmetic")
        a = f.after("modify", r"\boxed{3}")
        self.assertNotIn("terminate", f.legal())
        self.assertEqual(f.submission, "")
        self.assertEqual(a.gate, "draft")
        self.assertEqual(s.submission, "4")
        self.assertNotIn("FAIL", s.context())
        self.assertEqual(f.gate, "FAIL")
        h = {"gate": "FAIL", "actions": ["modify", "critique"], "lcb": 0.2}
        r, _ = run_path(self.net, self.b, self.row, self.cfg, 1, [h], "repair", (f, 100))
        self.assertEqual(r["route"][:2], h["actions"])
        self.assertGreater(r["tokens"], 100)
        self.assertEqual(r["hit"], 1)

    def test_cost_and_weights(self):
        for m in ("tree", "flat", "puppeteer", "reinforce", "tree_leaf"):
            edges, leaves, stats = sample(self.net, self.b, self.row, self.cfg, m, 42)
            self.assertLessEqual(len(leaves), self.cfg.width)
            self.assertEqual(sum(e.tokens for e in edges), stats["agent_tokens"])
            self.assertAlmostEqual(sum(e.weight for e in edges if e.parent == -1), 1)
            for leaf in leaves:
                self.assertEqual(sum(edges[i].tokens for i in leaf["path"]), leaf["tokens"])
            if m == "tree":
                self.assertEqual(len(leaves), 4)
                roots = [e for e in edges if e.parent == -1]
                self.assertEqual([e.weight for e in roots], [0.5, 0.5])
                self.assertEqual(
                    stats["logical_tokens"] - stats["agent_tokens"], sum(e.tokens for e in roots)
                )
            if m == "flat":
                self.assertEqual(stats["reuse"], 0)
            old = self.net.fc4.weight.detach().clone()
            update(self.net, torch.optim.Adam(self.net.parameters()), edges, m, self.cfg)
            self.assertFalse(torch.equal(old, self.net.fc4.weight))

    def test_credit_and_discovery(self):
        a, l, _ = sample(self.net, self.b, self.row, self.cfg, "tree", 5)
        b, m, _ = sample(self.net, self.b, self.row, self.cfg, "tree_leaf", 5)
        self.assertEqual(l, m)
        self.assertEqual([e.a for e in a], [e.a for e in b])
        self.assertTrue(any(e.advantage != f.advantage for e, f in zip(a, b)))
        records = list(fragments(a, l, "q"))
        self.assertTrue(records)
        self.assertEqual(records, list(fragments(a, l + l, "q")))
        for r in records:
            self.assertTrue(any(e.parent == r["entry"] and e.role == r["actions"][1] for e in a))

    def test_forced_depth_and_no_leakage(self):
        h = {"gate": "start", "actions": ["planning", "reasoning"], "lcb": 0.2}
        self.cfg.depth = 2
        r, _ = run_path(self.net, self.b, self.row, self.cfg, 4, [h], "on")
        self.assertEqual((r["routes"], r["calls"], r["hit"]), (0, 2, 1))
        r2, _ = run_path(self.net, self.b, dict(self.row, answer="888"), self.cfg, 4, [h], "on")
        self.assertEqual((r["route"], r["answer"]), (r2["route"], r2["answer"]))
        p = list(validate_one(self.net, self.b, self.row, self.cfg, 4, [h]))
        self.assertEqual(len(p), 1)
        self.assertEqual(p[0]["prefix"], 0)
        s = State("1 + 2").after("planning", "add")
        r, _ = run_path(
            self.net, self.b, self.row, self.cfg, 4, [dict(h, gate="planned")], "on", (s, 17)
        )
        self.assertEqual(r["hit"], 0)

    def test_fallback_after_invalid_second_action(self):
        h = {"gate": "start", "actions": ["reasoning", "critique"], "lcb": 0.2}
        self.cfg.depth = 2

        def missing(state, action, rng):
            return state.after(action, "truncated"), 42

        with patch.object(self.b, "call", missing):
            r, _ = run_path(self.net, self.b, self.row, self.cfg, 4, [h], "on")
        self.assertEqual((r["aborted"], r["calls"], r["routes"]), (1, 2, 1))
        self.assertNotIn("critique", r["route"])

    def test_registration(self):
        h = {"gate": "start", "actions": ["reflect", "critique"]}
        pairs = [
            dict(
                **h,
                id=str(i),
                diff=0.25,
                extra=0.0,
                macro_tokens=200,
                delta_tokens=-20,
                delta_ok=0,
                same=0,
                aborted=0,
            )
            for i in range(4)
        ]
        self.assertFalse(register([h], pairs[:1], self.cfg)[0]["accepted"])
        report = register([h], pairs, self.cfg)[0]
        self.assertTrue(report["accepted"])
        self.assertFalse(report["sequence_supported"])
        with self.assertRaises(ValueError):
            register([h], pairs + pairs, self.cfg)

    def test_paired(self):
        a = [{"id": "q", "seed": i, "ok": i} for i in (0, 1)]
        b = [dict(r, ok=0) for r in a]
        result = compare(a, b, ["ok"])
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["ok"]["mean"], 0.5)
        with self.assertRaises(ValueError):
            compare(a, b[:1], ["ok"])

    def test_independent_host(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(devices(True), ["0"])
            self.assertEqual(devices(False), ["0", "1"])
            os.environ["CUDA_VISIBLE_DEVICES"] = "4"
            self.assertEqual(devices(True), ["4"])
            with patch("pilot.dual.ready", return_value=True) as ready:
                check_endpoints(single=True)
                self.assertEqual(
                    [args.args[0] for args in ready.call_args_list],
                    ["http://127.0.0.1:8101/v1", "http://127.0.0.1:8100/v1"],
                )

    def test_two_host_reports(self):
        def report(host, methods):
            row = dict.fromkeys(EVAL, 0)
            row.update(id="q", seed=7, protocol="equal")
            return {
                "host": host,
                "split": "dev",
                "settings": {"seed": 7},
                "hashes": {"dev": "hash"},
                "methods": {m: {"scores": [row.copy()]} for m in methods},
            }

        a = report("a", ("flat", "tree_leaf"))
        b = report("b", ("tree", "puppeteer"))
        b["methods"]["tree"]["scores"][0]["ok"] = 1
        joined = merge(a, b)
        for key in ("tree-v-flat", "credit", "tree-v-puppeteer"):
            self.assertEqual(joined[key]["ok"]["mean"], 1)
        for field, value in (("hashes", {}), ("settings", {"seed": 8}), ("split", "aime25")):
            with self.assertRaises(ValueError):
                merge(a, b | {field: value})
        with self.assertRaises(ValueError):
            merge(b, a)

    def test_dual_gpu_isolation(self):
        with patch.dict(os.environ, {}, clear=True):
            ports = set()
            for lane, gpu in enumerate(("3", "5")):
                for kind in ("agent", "embed"):
                    cmd, env = configuration(lane, gpu, kind)
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], gpu)
                    address = endpoints(lane)[kind.upper() + "_URL"]
                    self.assertEqual(address, f"http://127.0.0.1:{env['SERVE_PORT']}/v1")
                    self.assertIn("--enforce-eager", cmd)
                    ports.add(env["SERVE_PORT"])
            self.assertEqual(ports, {"8100", "8101", "8200", "8201"})

    def test_parallel_same_rollouts(self):
        for method in ("flat", "tree", "tree_leaf", "puppeteer"):
            serial = sample(self.net, Backend(True), self.row, self.cfg, method, 55)
            pooled = sample(self.net, Backend(True, workers=2), self.row, self.cfg, method, 55)
            self.assertEqual(serial[1:], pooled[1:])
            for a, b in zip(serial[0], pooled[0], strict=True):
                self.assertEqual(
                    (a.parent, a.a, a.tokens, a.advantage, a.state),
                    (b.parent, b.a, b.tokens, b.advantage, b.state),
                )

    def test_out_of_order_completions(self):
        ready = Event()
        b = Backend(workers=2)

        def respond(kind, body):
            if body["seed"] == 1:
                self.assertTrue(ready.wait(timeout=5))
            else:
                ready.set()
            return {
                "choices": [{"message": {"content": r"\boxed{" + str(body["seed"]) + "}"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": body["seed"]},
            }

        with patch.object(b, "post", side_effect=respond):
            results = b.call_level([(State("1 + 2"), "reasoning", i) for i in (1, 2)])
        self.assertEqual([(s.answer, c) for s, c in results], [("1", 9), ("2", 10)])
        self.assertEqual((b.usage["calls"], b.usage["prompt"], b.usage["completion"]), (2, 16, 3))

    def test_real_backend_contract(self):
        backend = Backend()
        backend.dim = 2
        s = State("example")
        with patch.object(
            backend,
            "post",
            side_effect=[
                {"data": [{"embedding": [0, 2]}], "usage": {"prompt_tokens": 4}},
                {
                    "choices": [{"message": {"content": r"\boxed{5}"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 12},
                },
            ],
        ) as post:
            self.assertEqual(backend.encode(s).tolist(), [0, 1])
            nxt, tokens = backend.call(s, "reasoning", 123)
            self.assertEqual(nxt.answer, "5")
            self.assertEqual(tokens, 25)
            self.assertEqual(backend.usage["truncated"], 1)
            self.assertEqual(post.call_args.args[1]["seed"], 123)
