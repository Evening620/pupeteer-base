"""Shared, offline Puppeteer action space and one-generation transitions."""

import json
import re
from dataclasses import dataclass, field, replace

from pydantic_monty import Monty, MontyError

from pilot.data import boxed
from pilot.runtime import PERSONAS, STOP, Backend, State

from .data import integer

# Keep the output coordinates in the same order as personas.jsonl, even for masked tools.
ACTIONS = tuple(PERSONAS)
ONLINE = {"search_arxiv", "search_bing", "access_website"}
TOOLS = {"run_python", "read_file"}
SOLVE = {"reasoning", "reflect", "modify", "summarize", "conclude"}
INSTRUCTIONS = {
    "reasoning": "Derive a complete solution step by step.",
    "reflect": "Try an independent approach, checking earlier assumptions.",
    "modify": "Identify and repair the specific flaw or missing answer format. Give the corrected solution.",
    "summarize": "Synthesize the previous work into a checked solution.",
    "conclude": "Finish the problem and give a justified final answer.",
    "planning": "Outline a concise plan. Do not give a final answer.",
    "question": "Ask and solve one useful sub-question. Do not give a final answer.",
    "critique": "Check the most recent proposed answer. Begin with PASS, FAIL or UNKNOWN. For FAIL identify the exact mathematical mistake and provide evidence. Do not replace the answer.",
    "run_python": "Compute something useful. Return only Python code using print, arithmetic, loops and math. No files, network, third party libraries or input().",
    "read_file": "Return only one filename to inspect: problem.txt (original task), history.txt (branch history) or python.txt (last Python result if present).",
}
assert set(ACTIONS) == INSTRUCTIONS.keys() | ONLINE | {STOP}


def run_tool(role, text, state):
    """No host paths, OS callbacks, network access or access to the grading row."""
    arg = re.sub(r"^\s*```(?:python|json)?\s*|\s*```\s*$", "", text.strip())
    try:
        if arg.startswith("{"):
            obj = json.loads(arg)
            if (
                not isinstance(obj, dict)
                or obj.get("action", role) != role
                or not isinstance(obj.get("parameter"), str)
            ):
                return False, "Invalid tool parameter"
            arg = obj["parameter"]
        if role == "read_file":
            files = {"problem.txt": state.problem, "history.txt": state.context()}
            for a, t in state.history:
                if a == "run_python":
                    files["python.txt"] = t
            name = arg.strip().strip('"')
            return (
                (True, files[name][-3000:])
                if name in files
                else (False, "Unknown branch file")
            )
        if role != "run_python":
            return False, "Disabled"
        output = []

        def capture(_, part):
            if len(output) < 1024:
                output.append(part[:2000])

        Monty(arg).run(
            limits={
                "max_duration_secs": 2,
                "max_memory": 32_000_000,
                "max_recursion_depth": 150,
                "max_allocations": 2_000_000,
            },
            print_callback=capture,
        )
        result = "".join(output).strip()
        return (True, result[:2000]) if result else (False, "No printed output")
    except (MontyError, ValueError, OverflowError, RecursionError) as e:
        return False, str(e)[:400]


@dataclass(frozen=True)
class Branch(State):
    malformed: bool = False
    generation: dict = field(default_factory=dict, compare=False, repr=False)

    def legal(self, final=False):
        valid = {"reasoning", "reflect"}
        if self.history:
            valid.update(("conclude", "summarize"))
        if self.answer or self.malformed:
            valid.add("modify")
        if self.answer and self.verdict != "FAIL":
            valid.add(STOP)
        if not final:
            valid.update(TOOLS | {"question"})
            if not self.history:
                valid.add("planning")
            if self.answer and not self.verdict:
                valid.add("critique")
        return valid

    def after(self, action, text):
        if action not in self.legal() or action == STOP:
            raise ValueError(action)
        nxt = replace(self, history=self.history + ((action, text),))
        if action == "critique":
            tag = re.match(r"^[*#\s]*(PASS|FAIL|UNKNOWN)\b", text, re.IGNORECASE)
            return replace(nxt, verdict=tag[1].upper() if tag else "UNKNOWN")
        if action in SOLVE:
            ans = boxed(text)
            if self.aime:
                ans = integer(ans)
            return replace(nxt, answer=ans, verdict="", malformed=not ans)
        return nxt

    def compact(self, limit):
        # Qwen byte-level tokens: bound the history by bytes, leave room for chat framing.
        remaining = limit - len(State(self.problem, self.aime).context().encode())
        if remaining < 256:
            raise ValueError("Problem too long for configured context")
        history = []
        for role, text in reversed(self.history):
            remaining -= len(role) + 8
            if remaining <= 40:
                break
            raw = text.encode()
            if len(raw) > remaining:
                text = "[...trimmed...] " + raw[-(remaining - 20) :].decode(
                    errors="ignore"
                )
            history.append((role, text))
            remaining -= len(raw)
        return replace(self, history=tuple(reversed(history)))


class OfflineBackend(Backend):
    def __init__(self, *, context=10240, **kwargs):
        super().__init__(**kwargs)
        self.limit = context - self.max_tokens - 640
        if not self.mock and not self.raw_hidden:
            raise ValueError("Expected Skywork Reward V2 encoder")

    def encode(self, state):
        compact = state.compact(self.limit)
        self.usage.update(trimmed_states=int(compact.history != state.history))
        return super().encode(compact)

    def call(self, state, action, rng):
        instruction = INSTRUCTIONS[action]
        if action in SOLVE:
            instruction += (
                r" Finish within the token limit with one LaTeX \boxed{answer}."
            )
        system = PERSONAS[action] + " " + instruction
        context = state.compact(self.limit).context()
        if self.mock:
            x, y = map(int, re.findall(r"\d+", state.problem))
            text = {
                "run_python": f"print({x}+{y})",
                "read_file": "problem.txt",
                "critique": "PASS"
                if state.answer == str(x + y)
                else "FAIL: arithmetic error",
                "planning": "Add the integers.",
                "question": "What is the first term?",
            }.get(
                action,
                "missing box"
                if rng % 7 == 0
                else r"\boxed{" + str(x + y + (rng % 3 == 0)) + "}",
            )
            p, c, cached, cut = len((system + context).split()), len(text.split()), 0, 0
        else:
            response = self.post(
                "AGENT",
                {
                    "model": self.agent,
                    "seed": rng,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": self.max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": context},
                    ],
                },
            )
            choice, u = response["choices"][0], response["usage"]
            text = choice["message"]["content"] or ""
            p, c = u["prompt_tokens"], u["completion_tokens"]
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            cut = int(choice.get("finish_reason") == "length")
        extra = {}
        if action in TOOLS:
            ok, result = run_tool(action, text, state)
            extra = {"tool_calls": 1, "tool_success": int(ok)}
            text += f"\n[tool {'ok' if ok else 'error'}]\n{result}"
        usage = dict(
            calls=1, prompt=p, completion=c, cached=cached, truncated=cut, **extra
        )
        with self._usage_lock:
            self.usage.update(usage)
        return replace(state.after(action, text), generation=usage), p + c
