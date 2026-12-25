"""AIME adapter for the released Reasoning_Agent, with a shared per-question ledger."""

import json
import logging
import re
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

from comparison.agents import ONLINE, TOOLS
from comparison.data import integer
from pilot.data import boxed, read
from pilot.runtime import STOP, Backend, seed
from puppeteer.agent.agent_info.global_info import GlobalInfo
from puppeteer.agent.reasoning_agent import Reasoning_Agent
from puppeteer.model.model_config import ModelConfig, model_registry

from .tools import branch_files, local_tool
from .web import web_tool

ROOT = Path(__file__).resolve().parents[1] / "puppeteer"


class Pool:
    def __init__(self, web):
        self.personas = [
            p
            for p in read(ROOT / "personas/personas.jsonl")
            if web or p["actions"][0] not in ONLINE
        ]
        self.actions = tuple(p["actions"][0] for p in self.personas)
        self.roles = tuple(p["name"] for p in self.personas)
        self.web_ids = [i for i, a in enumerate(self.actions) if a in ONLINE]


PROMPTS = json.loads((ROOT / "prompts/general/answer_prompt.json").read_text())
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
model_registry.register_model(
    MODEL, ModelConfig(MODEL, "query_local", MODEL, "local", 4096, 4)
)
LOG = logging.getLogger("aligned")


def number(raw):
    """An explicit final answer supersedes boxes in the earlier reasoning."""
    candidate = raw.rsplit("FINAL ANSWER:", 1)[-1].strip()
    return integer(candidate) or integer(boxed(candidate))


def marked_number(raw):
    """Reasoning may contain intermediate numbers. Require a final marker or box."""
    return number(raw) if "FINAL ANSWER:" in raw else integer(boxed(raw))


BOX_HINT = r"For an AIME final answer you may use FINAL ANSWER: \boxed{n}, where n is an integer from 0 to 999."


def new_problem(question):
    info = GlobalInfo(-1, "", {"type": "GSM-Hard", "Question": question}, LOG)
    info.dialogs = {}
    return info


class History:
    def __init__(self, info):
        self.messages = []
        for role in info.agent_role_list():
            self.messages.extend(deepcopy(info.dialogs[role][1]))
        if not self.messages:
            self.messages = [
                {
                    "role": "system",
                    "content": "You are an assistant. Your task is to "
                    + info.task["Question"],
                }
            ]
        # RewardModelTokenRepresentation.truncate
        while sum(len(m["content"]) for m in self.messages) > 12000:
            for m in self.messages:
                m["content"] = m["content"][-max(1, int(0.75 * len(m["content"]))) :]

    def reward_messages(self):
        return self.messages

    def context(self):
        return json.dumps(self.messages)


class LocalBackend(Backend):
    temperature = 0.1

    def post(self, kind, body):
        # Only retry rejected (not generated) prompts exceeding the vLLM context.
        body = deepcopy(body)
        while True:
            try:
                return super().post(kind, body)
            except RuntimeError as exc:
                if "HTTP 400" not in str(exc) or not re.search(
                    "context length|too long|maximum model length",
                    str(exc),
                    re.IGNORECASE,
                ):
                    raise
                msg = max(body["messages"], key=lambda m: len(m["content"]))
                if len(msg["content"]) < 512:
                    raise
                text = msg["content"]
                msg["content"] = (
                    text[: len(text) // 4] + " [...] " + text[-len(text) // 2 :]
                )
                self.usage.update(context_trims=1)

    def generate(self, messages, rng):
        if isinstance(messages, str):
            messages = [
                {"role": "system", "content": "You are an assistant"},
                {"role": "user", "content": messages},
            ]
        if self.mock:
            text = "FINAL ANSWER: 7"
            last = messages[-1]["content"]
            if "several answer candidates" in last:
                text = "7"
            elif "chosen to write" in last:
                text = json.dumps({"action": "run_python", "parameter": "print(7)"})
            elif "chosen to read" in last:
                text = json.dumps({"action": "read_file", "parameter": "problem.txt"})
            elif "Return in json format" in last:
                text = json.dumps({"parameter": "mathematics"})
            elif "Repair this Python program" in last:
                text = "print(7)"
            return text, len(str(messages).split()), len(text.split()), False
        result = self.post(
            "AGENT",
            {
                "model": self.agent,
                "messages": messages,
                "seed": rng,
                "temperature": self.temperature,
                "top_p": 1.0,
                "max_tokens": 4096,
            },
        )
        choice, u = result["choices"][0], result["usage"]
        return (
            choice["message"]["content"],
            u["prompt_tokens"],
            u["completion_tokens"],
            choice["finish_reason"] == "length",
        )


class Ledger:
    def __init__(self, backend, budget, rng, pool):
        self.pool = pool
        self.backend, self.budget, self.rng = backend, budget, rng
        self.calls = []
        self.reserved = 0

    @property
    def free(self):
        return self.budget - len(self.calls) - self.reserved

    def query(self, role, kind, messages):
        if self.free <= 0:
            raise RuntimeError("LLM budget exceeded")
        rng = seed(self.rng, len(self.calls), role, kind)
        if not self.backend.mock:
            print(
                f"  [生成 {len(self.calls) + 1}/{self.budget}] {role} {kind}",
                file=sys.stderr,
                flush=True,
            )
        text, p, c, cut = self.backend.generate(messages, rng)
        self.calls.append(
            {
                "agent": role,
                "kind": kind,
                "prompt": p,
                "completion": c,
                "truncated": cut,
                "seed": rng,
                "output": text,
            }
        )
        self.backend.usage.update(calls=1, prompt=p, completion=c, truncated=int(cut))
        return text, p + c

    def aggregate(self, info, role):
        candidates = valid_candidates(info)
        if not candidates:
            return "", 0
        prompt = "\n".join(PROMPTS["gsm_aggregation"]).format(
            str([a + "\n" for a in candidates])
        )
        prompt += (
            "\nFor AIME, a single \\boxed{n} is also accepted instead of plain digits."
        )
        text, cost = self.query(role, "aggregate", prompt)
        return number(text), cost


def valid_candidates(info):
    return [n for raw in info.state_answers if (n := number(raw))]


class ToolParameters:
    """Parse JSON without rewriting Python strings. At most one paid repair."""

    def __init__(self, agent):
        self.agent = agent

    def json_reformat(self, text, max_try_times):
        agent = self.agent
        role = agent.action
        for attempt in range(2):
            raw = text.strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = re.sub(
                    r"^```(?:json|python|py)?\s*", "", raw[:-3], flags=re.IGNORECASE
                ).strip()
            try:
                obj = json.loads(raw)
            except (ValueError, RecursionError):
                obj = None
            param = obj.get("parameter") if isinstance(obj, dict) else None
            if role == "read_file":
                if param is None:
                    param = raw.strip('"')
                if isinstance(param, str) and param.strip() in agent.files:
                    return {"action": role, "parameter": param.strip()}
            elif isinstance(param, str) and param.strip():
                return {"action": role, "parameter": param}
            elif (
                role == "run_python"
                and not raw.startswith("{")
                and ("print(" in raw or text.lstrip().startswith("```python"))
            ):
                return {"action": role, "parameter": raw}
            if attempt or agent.ledger.free <= 1:
                break
            hint = (
                " Choose exactly one filename from " + ", ".join(agent.files)
                if role == "read_file"
                else ""
            )
            text, _ = agent.ledger.query(
                role,
                "json_repair",
                "Return only a JSON object with string fields action and parameter for "
                + role
                + "."
                + hint
                + "\n"
                + text,
            )
        return {"action": role, "parameter": ""}


class LocalAgent(Reasoning_Agent):
    def __init__(self, index, ledger):
        persona = ledger.pool.personas[index]
        self.ledger = ledger
        self.action = ledger.pool.actions[index]
        super().__init__(
            ledger.pool.roles[index],
            persona["role_prompt"],
            index,
            MODEL,
            persona["actions"],
            persona["policy"],
        )
        self.json_format = ToolParameters(self)
        self.json_turns = 1
        self.answered_tool = False

    def _query(self, query):
        # Keep the role and JSON schema. Describe only available tool resources.
        if not self.answered_tool and self.action == "read_file":
            query = query.replace("data.txt", "problem.txt")
            query += (
                "\nOnly these files exist: "
                + ", ".join(self.files)
                + ". Use the exact filename. problem.txt contains the question, history.txt the current branch."
            )
        if not self.answered_tool and self.action == "run_python":
            query = query.replace(
                "using only standard python libraries",
                "using Python standard libraries or SymPy",
            )
            query += "\nUse print for the result. itertools, fractions, math and sympy are available. No files or network."
        if self.answered_tool or (
            self.action not in (TOOLS | ONLINE)
            and "FINAL ANSWER:" in query.partition("*Your previous reasoning")[0]
        ):
            query += "\n" + BOX_HINT
        return super()._query(query)

    def _get_query_function(self):
        def query(messages, system_prompt=None):
            if isinstance(messages, str):
                if not self.ledger.free:
                    return "", 0
                kind = "json_repair"
            elif self.action not in (TOOLS | ONLINE):
                kind = "reasoning"
            else:
                kind = "tool_answer" if self.answered_tool else "tool_parameter"
            return self.ledger.query(self.action, kind, messages)

        return query

    def _tool_operation(self, action, global_info):
        role = action["action"]
        if role in ONLINE:
            self.answered_tool = True
            if not self.ledger.free:
                return False, "No generation left for tool answer"
            self.ledger.backend.usage.update(tool_executions=1)
            if self.ledger.backend.mock:
                return True, "mock web result"
            return web_tool(role, action.get("parameter"), self.ledger.backend.usage)
        if role not in TOOLS:
            raise ValueError(role)
        arg = action.get("parameter", "")
        if not arg:
            self.ledger.backend.usage.update(tool_invalid_parameter=1)
            return False, "Missing or invalid tool parameter"
        self.ledger.backend.usage.update(tool_executions=1)
        ok, data = local_tool(role, str(arg), global_info)
        self.answered_tool = True
        if not ok and role == "run_python" and self.ledger.free >= 2:
            fixed, _ = self.ledger.query(
                role,
                "repair_python",
                "Repair this Python program. Return only Python code with a printed result. "
                "Use standard libraries or SymPy. No external resources.\n"
                + arg
                + "\nError: "
                + data,
            )
            self.ledger.backend.usage.update(tool_executions=1, python_repairs=1)
            ok, data = local_tool(role, fixed, global_info)
        if ok and self.ledger.free < 1:
            raise RuntimeError("Missing reserved tool answer")
        return ok, data

    def execute(self, info):
        self.files = branch_files(info) if self.action == "read_file" else {}
        previous = info.dialogs.get(self.role, ([], []))[0]
        self.activate(info, previous)
        start = len(self.ledger.calls)
        count = len(info.answers)
        action, done = self.take_action(info)
        # Upstream may append arbitrary text after FINAL ANSWER. Store only validated
        # numeric candidates and never extract votes from tool parameters or raw stdout.
        del info.answers[count:]
        for call in self.ledger.calls[start:]:
            if call["kind"] in ("reasoning", "tool_answer"):
                value = marked_number(call["output"])
                if value:
                    info.add_answer(value)
        if self.action != STOP:
            action.result["answer"] = info.answers[-1] if info.answers else ""
        self.deactivate()
        info.dialogs[self.role] = (self.dialog_history, self.simplified_dialog_history)
        info.workflow.add_action(action)
        assert done == (self.action == STOP)
        return action


def vote(answers):
    # The released majority_vote resolves ties by last distinct candidate.
    counts = Counter(a for a in answers if a)
    return max(reversed(counts), key=counts.get) if counts else ""
