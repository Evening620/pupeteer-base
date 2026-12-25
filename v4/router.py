"""Separate frozen question/history vectors and explicit, observable branch state."""

from collections import Counter
from dataclasses import dataclass
from itertools import takewhile

import torch
from torch import nn

from comparison.agents import ACTIONS, ONLINE, TOOLS, Branch

OFFLINE = tuple(a for a in ACTIONS if a not in ONLINE)


@dataclass(frozen=True)
class PathState(Branch):
    parent_width: int = 0
    parent_entropy: float = 0
    parent_prob: float = 0
    truncated: bool = False
    changed: bool = False
    tool_ok: bool | None = None
    python_result: str | None = None

    def structure(self, depth_limit, budget, free, active, final):
        sequence = [role for role, _ in self.history]
        counts = Counter(sequence)
        last = sequence[-1] if sequence else ""
        repeats = sum(1 for _ in takewhile(lambda a: a == last, reversed(sequence)))
        return {
            "depth": len(sequence) / depth_limit,
            "remaining": free / budget,
            "active": active / budget,
            "final": int(final),
            "parent_width": self.parent_width / 4,
            "parent_entropy": self.parent_entropy,
            "parent_prob": self.parent_prob,
            "consecutive": repeats / depth_limit,
            "has_answer": int(bool(self.answer)),
            "can_submit": int(bool(self.submission)),
            "answer_changed": int(self.changed),
            "malformed": int(self.malformed),
            "truncated": int(self.truncated),
            "passed": int(self.verdict == "PASS"),
            "failed": int(self.verdict == "FAIL"),
            "unknown": int(self.verdict == "UNKNOWN"),
            "tool_count": sum(counts[a] for a in TOOLS) / depth_limit,
            "tool_ok": int(self.tool_ok is True),
            "tool_failed": int(self.tool_ok is False),
            **{f"last_{a}": int(last == a) for a in OFFLINE},
            **{f"count_{a}": counts[a] / depth_limit for a in OFFLINE},
        }


FEATURES = tuple(PathState("").structure(5, 32, 32, 1, False))


@dataclass(frozen=True)
class Text:
    value: str

    def reward_messages(self):
        return [{"role": "user", "content": self.value}]

    def context(self):
        return self.value


def path_text(history, limit):
    """Keep every step in time order. Share space with longer turns after short ones fit."""
    parts = [text.encode() for _, text in history]
    remaining = limit - sum(len(a) + 5 for a, _ in history)
    trimmed = False
    for rank, i in enumerate(sorted(range(len(parts)), key=lambda i: len(parts[i]))):
        quota = remaining // (len(parts) - rank)
        if len(parts[i]) > quota:
            if quota < 40:
                raise ValueError("History budget too small to retain each step")
            head = quota // 4
            parts[i] = (
                parts[i][:head]
                + b" [...trimmed...] "
                + parts[i][-(quota - head - 20) :]
            )
            trimmed = True
        remaining -= len(parts[i])
    return "\n\n".join(
        f"[{a}]\n{part.decode(errors='ignore')}"
        for (a, _), part in zip(history, parts, strict=True)
    ), trimmed


def encode_node(backend, question, state, features):
    history = torch.zeros_like(question)
    if state.history:
        text, trimmed = path_text(state.history, backend.limit)
        backend.usage.update(trimmed_states=int(trimmed))
        history = backend.encode(Text(text))
    z = torch.tensor([features[k] for k in FEATURES], dtype=question.dtype)
    return torch.cat((question, history, z))


class Router(nn.Module):
    def __init__(self, dim, seed):
        super().__init__()
        self.dim = dim
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.project = nn.Sequential(
                nn.LayerNorm(dim, elementwise_affine=False),
                nn.Linear(dim, 64, bias=False),
                nn.GELU(),
            )
            self.structure = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.GELU())
            self.head = nn.Sequential(
                nn.Linear(160, 64),
                nn.GELU(),
                nn.Linear(64, len(ACTIONS)),
                nn.Softmax(dim=-1),
            )

    def forward(self, x):
        q, h, z = x.split([self.dim, self.dim, len(FEATURES)], dim=-1)
        return self.head(
            torch.cat([self.project(q), self.project(h), self.structure(z)], dim=-1)
        )
