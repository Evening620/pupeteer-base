"""Frozen agent/encoder interfaces, immutable branch state, and usage accounting."""

import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from .data import BASE, boxed, read

SKYWORK = "Skywork/Skywork-Reward-V2-Qwen3-8B"

ROLES = ("planning", "reasoning", "reflect", "critique", "modify", "terminate")
STOP = ROLES[-1]
PERSONAS = {
    p["actions"][0]: p["role_prompt"]
    for p in read(BASE.parent / "puppeteer/personas/personas.jsonl")
}
RULE = {
    "planning": "Outline a short strategy. Do not give an answer.",
    "reasoning": "Derive a complete solution. Finish with exactly one LaTeX \\boxed{answer}.",
    "reflect": "Use an independent approach to solve the problem. Finish with one \\boxed{answer}.",
    "critique": "Check the latest solution carefully. Begin with PASS, FAIL or UNKNOWN. "
    "Give concrete evidence. Do not replace the answer.",
    "modify": "Revise the solution using the feedback, show the corrected derivation and "
    "finish with one \\boxed{answer}.",
}


def seed(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class State:
    problem: str
    aime: bool = False
    history: tuple = ()
    answer: str = ""
    verdict: str = ""

    @property
    def gate(self):
        if not self.history:
            return "start"
        if not self.answer:
            return "planned" if self.history[-1][0] == "planning" else "no_answer"
        return self.verdict or "draft"

    def legal(self):
        valid = {"reasoning", "reflect"}
        if not self.history:
            valid.add("planning")
        if self.answer:
            valid.add("modify")
            if not self.verdict:
                valid.add("critique")
            if self.verdict != "FAIL":
                valid.add(STOP)
        return [a for a in ROLES if a in valid]

    def context(self):
        intro = "Return an integer from 0 to 999 for the final answer.\n" if self.aime else ""
        return (
            intro
            + "Problem:\n"
            + self.problem
            + "".join(f"\n\n[{a}]\n{t}" for a, t in self.history)
        )

    def reward_messages(self):
        # No system prompt, generation prefix, gold labels or future observations.
        question = State(self.problem, self.aime).context()
        messages = [{"role": "user", "content": question}]
        if self.history:
            history = "\n\n".join(f"[{a}]\n{t}" for a, t in self.history)
            messages.append({"role": "assistant", "content": history})
        return messages

    def after(self, action, text):
        if action not in self.legal() or action == STOP:
            raise ValueError(action)
        answer, verdict = self.answer, self.verdict
        if action == "critique":
            tag = re.match(r"^\s*[*#\s]*(PASS|FAIL|UNKNOWN)\b", text, re.IGNORECASE)
            verdict = tag.group(1).upper() if tag else "UNKNOWN"
        elif action != "planning":
            answer, verdict = boxed(text), ""
        return State(self.problem, self.aime, self.history + ((action, text),), answer, verdict)

    @property
    def submission(self):
        return "" if self.verdict == "FAIL" else self.answer


class Backend:
    def __init__(self, mock=False, max_tokens=1536, workers=1):
        self.mock = mock
        self.max_tokens = max_tokens
        self.agent = os.getenv("AGENT_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
        self.encoder = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")
        self.raw_hidden = self.encoder == SKYWORK and not mock
        self.dim = 32 if mock else int(os.getenv("EMBED_DIM", "4096"))
        if self.raw_hidden and self.dim != 4096:
            raise ValueError("Skywork-Reward-V2-Qwen3-8B requires EMBED_DIM=4096")
        self.usage = Counter()
        self.workers = workers
        self._usage_lock = Lock()

    def call_level(self, requests):
        """Only independent agent calls run concurrently. Commit results in edge order."""

        def execute(args):
            state, action, rng = args
            return (state, 0) if action == STOP else self.call(state, action, rng)

        if self.workers == 1 or len(requests) < 2:
            return [execute(r) for r in requests]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(execute, requests))

    def post(self, kind, body):
        is_emb = kind == "EMBED"
        base = os.getenv(kind + "_URL", f"http://127.0.0.1:{8001 if is_emb else 8000}/v1")
        url = base.rstrip("/") + ("/embeddings" if is_emb else "/chat/completions")
        headers = {"Content-Type": "application/json"}
        key = os.getenv(kind + "_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            with urlopen(Request(url, json.dumps(body).encode(), headers), timeout=300) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read(1500).decode(errors="replace")
            raise RuntimeError(f"{url} HTTP {exc.code}: {detail}") from exc

    def encode(self, state):
        if self.mock:
            ids = hashlib.sha256(state.context().encode()).digest()
            vector, n = [x - 127.5 for x in ids], len(state.context().split())
        else:
            body = {"model": self.encoder, "encoding_format": "float"}
            if self.raw_hidden:
                body.update(
                    messages=state.reward_messages(),
                    normalize=False,
                    add_generation_prompt=False,
                    add_special_tokens=False,
                )
            else:
                body["input"] = [state.context()]
            r = self.post("EMBED", body)
            vector, n = r["data"][0]["embedding"], r["usage"]["prompt_tokens"]
        x = torch.tensor(vector, dtype=torch.float32)
        if x.shape != (self.dim,) or not x.isfinite().all() or not x.norm():
            raise ValueError(f"Check EMBED_DIM and encoder response: {x.shape}")
        if self.raw_hidden and abs(x.norm().item() - 1) < 0.01:
            raise ValueError("Unit vector returned for Skywork. Check vLLM normalize=false.")
        self.usage.update(encoder_calls=1, encoder_tokens=n)
        if self.raw_hidden:
            return x
        return torch.nn.functional.normalize(x, dim=0)

    def call(self, state, action, rng):
        system = PERSONAS[action] + " " + RULE[action]
        if self.mock:
            # Toy arithmetic only. No access to gold and no simulated effect for a memory hit.
            i, j = map(int, re.findall(r"\d+", state.problem))
            if action == "critique":
                text = "PASS" if state.answer == str(i + j) else "FAIL: check arithmetic"
            elif action == "planning":
                text = "Add the two integers."
            else:
                text = r"\boxed{" + str(i + j + int(rng % 3 == 0)) + "}"
            p, c, cached, truncated = (
                len((system + state.context()).split()),
                len(text.split()),
                0,
                0,
            )
        else:
            r = self.post(
                "AGENT",
                {
                    "model": self.agent,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": state.context()},
                    ],
                    "seed": rng,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": self.max_tokens,
                },
            )
            choice, u = r["choices"][0], r["usage"]
            text = choice["message"]["content"]
            p, c = u["prompt_tokens"], u["completion_tokens"]
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            truncated = int(choice.get("finish_reason") == "length")
        with self._usage_lock:
            self.usage.update(calls=1, prompt=p, completion=c, cached=cached, truncated=truncated)
        return state.after(action, text), p + c
