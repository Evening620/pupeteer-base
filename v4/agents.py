"""V1.5 math roles and prompt settings, with V3's sandbox and generation ledger."""

import json
import re
from dataclasses import replace

from aligned.agents import LocalBackend, number
from aligned.tools import local_tool
from comparison.agents import INSTRUCTIONS, SOLVE, TOOLS
from pilot.runtime import PERSONAS, STOP

ANSWER = r" Finish within the token limit with one LaTeX \boxed{answer}, an integer from 0 to 999."
PYTHON = (
    "Compute something useful. Return only Python code with a printed result. "
    "Use standard libraries including itertools, fractions, math, or SymPy. No files, network or input()."
)


class Backend(LocalBackend):
    temperature = 0.7
    top_p = 0.9

    def __init__(self, mock=False, context=10240, max_tokens=3072):
        super().__init__(mock=mock, max_tokens=max_tokens)
        self.limit = context - max_tokens - 640
        if not mock and (not self.raw_hidden or self.limit < 3456):
            raise ValueError("Check Skywork and vLLM context length")

    def generate(self, messages, rng):
        if self.mock:
            system = messages[0]["content"]
            text = "FINAL ANSWER: 7" if rng % 3 else "FINAL ANSWER: 8"
            if system.endswith(PYTHON):
                text = "print(7)"
            elif "only one filename" in system:
                text = "problem.txt"
            elif "PASS, FAIL" in system:
                text = "FAIL: arithmetic mistake"
            return text, len(str(messages).split()), len(text.split()), False
        result = self.post(
            "AGENT",
            {
                "model": self.agent,
                "messages": messages,
                "seed": rng,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            },
        )
        choice, u = result["choices"][0], result["usage"]
        return (
            choice["message"]["content"] or "",
            u["prompt_tokens"],
            u["completion_tokens"],
            choice.get("finish_reason") == "length",
        )


def parameter(raw, role):
    text = (
        re.sub(r"^\s*```(?:json|text)?\s*\n|\n```\s*$", "", raw.strip())
        if role == "read_file" or raw.strip().startswith("```json")
        else raw.strip()
    )
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if obj.get("action", role) != role or not isinstance(
                obj.get("parameter"), str
            ):
                return ""
            text = obj["parameter"].strip()
        except (ValueError, RecursionError):
            return ""
    return text.strip('"`') if role == "read_file" else text


def execute(ledger, state, role):
    """Other scheduled edges are reserved. Only a spare call may pay for repair."""
    start = len(ledger.calls)
    if role == STOP:
        return state, "", None, 0
    context = state.compact(ledger.backend.limit).context()

    def ask(kind, instruction, extra=""):
        messages = [
            {"role": "system", "content": PERSONAS[role] + " " + instruction},
            {"role": "user", "content": context + extra},
        ]
        return ledger.query(role, kind, messages)[0]

    success = None
    if role in TOOLS:
        files = {"problem.txt": state.problem, "history.txt": context}
        if state.python_result is not None:
            files["python.txt"] = state.python_result
        instruction = (
            PYTHON
            if role == "run_python"
            else (
                "Return only one filename to inspect. Available files: "
                + ", ".join(files)
                + "."
            )
        )
        raw = ask("tool_parameter", instruction)
        for attempt in range(2):
            arg = parameter(raw, role)
            if not arg or (role == "read_file" and arg not in files):
                ledger.backend.usage.update(tool_invalid_parameter=1)
                success, data = False, "Invalid parameter"
            else:
                ledger.backend.usage.update(tool_executions=1)
                if role == "run_python":
                    success, data = local_tool(role, arg, None)
                else:
                    success, data = True, files[arg]
            if success or attempt or ledger.free < 2:
                break
            kind = "repair_python" if role == "run_python" else "json_repair"
            ledger.backend.usage.update(tool_repairs=1)
            raw = ask(
                kind,
                instruction,
                f"\nRepair the parameter.\n{raw[-3000:]}\nError: {data[-1500:]}",
            )
        text = f"{raw}\n[tool {'ok' if success else 'error'}]\n{data}"
        if success:
            ledger.backend.usage.update(tool_success=1)
            answer = ask(
                "tool_answer",
                "Use the tool result to solve the problem. Check the computation."
                + ANSWER,
                "\n" + text,
            )
            text += "\n[interpretation]\n" + answer
        nxt = state.after(role, text)
        if role == "run_python":
            nxt = replace(nxt, python_result=data)
        nxt = replace(nxt, tool_ok=success)
        candidate = number(answer) if success else ""
    else:
        text = ask("reasoning", INSTRUCTIONS[role] + (ANSWER if role in SOLVE else ""))
        nxt = state.after(role, text)
        candidate = number(text) if role in SOLVE else ""
    if candidate:
        nxt = replace(nxt, answer=candidate, verdict="", malformed=False)
    elif role in SOLVE or success:
        # A failed formatting attempt cannot resurrect a rejected answer.
        nxt = replace(nxt, answer=state.answer, verdict=state.verdict, malformed=True)
    calls = ledger.calls[start:]
    nxt = replace(
        nxt,
        changed=bool(candidate and state.answer and candidate != state.answer),
        truncated=any(c["truncated"] for c in calls),
    )
    return nxt, text, success, sum(c["prompt"] + c["completion"] for c in calls)
