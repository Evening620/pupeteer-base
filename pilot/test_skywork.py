import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .diagnostics import RoutingAudit
from .memory import run_path
from .runtime import SKYWORK, Backend, State
from .sampling import network
from .skywork import check_backend
from .skywork_model import PROBES, prepare_view


def response(x):
    return {"usage": {"prompt_tokens": 5}, "data": [{"embedding": x}]}


class Features(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"EMBED_MODEL": SKYWORK, "EMBED_DIM": "4096"}):
            self.backend = Backend()
        self.x = torch.arange(4096, dtype=torch.float32) / 4096

    def test_raw_last_hidden(self):
        state = PROBES[1].after("critique", "PASS")
        with patch.object(self.backend, "post", return_value=response(self.x.tolist())) as post:
            self.assertTrue(torch.equal(self.backend.encode(state), self.x))
            kind, body = post.call_args.args
            self.assertEqual(kind, "EMBED")
            self.assertEqual(body["model"], SKYWORK)
            self.assertFalse(body["normalize"])
            self.assertFalse(body["add_generation_prompt"])
            self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant"])
            self.assertIn("[critique]\nPASS", body["messages"][1]["content"])
            self.assertEqual(self.backend.usage["encoder_tokens"], 5)
            self.assertEqual(len(PROBES[0].reward_messages()), 1)
            self.assertIn("999", State("x", True).reward_messages()[0]["content"])

    def test_reject_wrong_features(self):
        for vector in ([3], [0] * 4096, [float("nan")] * 4096, (self.x / self.x.norm()).tolist()):
            with (
                patch.object(self.backend, "post", return_value=response(vector)),
                self.assertRaises(ValueError),
            ):
                self.backend.encode(PROBES[0])

    def test_reference(self):
        ref = [{"hidden": (self.x + i).tolist(), "tokens": 5} for i in range(3)]
        with (
            patch.object(self.backend, "post", side_effect=[response(r["hidden"]) for r in ref]),
            patch.object(self.backend, "call") as agent,
        ):
            stats = check_backend(self.backend, ref)
            self.assertEqual(stats[-1]["relative_error"], 0)
            agent.assert_called_once()
        with (
            patch.object(self.backend, "post", return_value=response((-self.x).tolist())),
            self.assertRaisesRegex(ValueError, "hidden mismatch"),
        ):
            check_backend(self.backend, ref)

    def test_replay_no_extra_calls(self):
        b = Backend(True)
        net = network(b, 7)
        cfg = SimpleNamespace(depth=5, penalty=0.1, scale=24000)
        audit = RoutingAudit()
        for i in (1, 2):
            row = {"id": str(i), "problem": f"{i} + 2", "answer": str(i + 2)}
            plain = run_path(net, b, row, cfg, 42)
            self.assertEqual(plain, run_path(net, b, row, cfg, 42, audit=audit))
        self.assertEqual(audit.summary()["root"]["swap"]["n"], 1)
        self.assertEqual(audit.summary()["root"]["zero"]["n"], 2)

    @unittest.skipUnless(find_spec("safetensors"), "needs safetensors in vLLM environment")
    def test_view(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            dst = src / "view"
            (src / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3ForSequenceClassification"],
                        "hidden_size": 4096,
                        "model_type": "qwen3",
                        "num_hidden_layers": 36,
                    }
                )
            )
            (src / "tokenizer_config.json").write_text("{}")
            one, two = "model-1.safetensors", "model-2.safetensors"
            save_file({"model.embed_tokens.weight": self.x}, src / one)
            save_file({"model.norm.weight": self.x, "score.weight": torch.ones(1, 4096)}, src / two)
            index = "model.safetensors.index.json"
            (src / index).write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": one,
                            "model.norm.weight": two,
                            "score.weight": two,
                        }
                    }
                )
            )
            prepare_view(src, dst)
            self.assertTrue((dst / one).is_symlink())
            self.assertIn("score.weight", load_file(src / two))
            self.assertNotIn("score.weight", load_file(dst / two))
            self.assertNotIn("score.weight", json.loads((dst / index).read_text())["weight_map"])
            self.assertTrue(torch.equal(load_file(dst / two)["model.norm.weight"], self.x))
