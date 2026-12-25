"""Shared, per-call Python runtime and read-only branch files."""

import ast
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from puppeteer.tools.base.register import ToolRegistry
from puppeteer.tools.code_interpreter import PythonInterpreter
from puppeteer.tools.file_read import FileRead

CACHE = Path(__file__).resolve().parents[1] / ".comparison-tools" / "wasm-cache"
TOOL_VERSIONS = {"wasi-python": "0.1.8", "wasmtime": "51.0.0"}


def clean_code(text):
    """Keep real code intact. Display an unprinted trailing expression locally."""
    block = re.search(
        r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    code = (block[1] if block else text).strip()
    if not code or len(code) > 32768 or "\0" in code:
        return ""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return code
    if (
        tree.body
        and isinstance(tree.body[-1], ast.Expr)
        and not any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "print"
            for n in ast.walk(tree)
        )
    ):
        last = tree.body[-1]
        last.value = ast.Call(
            func=ast.Name(id="print", ctx=ast.Load()), args=[last.value], keywords=[]
        )
        try:
            return ast.unparse(tree)
        except RecursionError:
            return code
    return code


def sandbox(code):
    from wasi_python import run

    # Pass source as an argument only. No host directories, environment or callbacks.
    result = run(
        ["-c", code],
        root=False,
        env={},
        memory_bytes=256 * 1024**2,
        deadline_s=10,
        output_bytes=16384,
        output_keep="tail",
        cache_dir=CACHE,
    )
    out = result.stdout.decode(errors="replace").strip()
    if result.exit_code != 0:
        err = result.stderr.decode(errors="replace").strip()
        return False, err[-1500:] or f"Sandbox stopped: {result.exit_code}"
    if not out:
        return False, "No printed output"
    if "stdout" in result.truncated or len(out) > 5000:
        # Long enumeration logs often end with the only usable answer.
        return True, "[earlier output truncated]\n" + out[-4950:]
    return True, out


def check_runtime():
    from importlib.metadata import version

    for name, wanted in TOOL_VERSIONS.items():
        if version(name) != wanted:
            raise RuntimeError(
                f"Expected {name}=={wanted}. Run bash 00_setup.sh client"
            )
    ok, text = sandbox(
        "from fractions import Fraction\nfrom itertools import combinations\nimport sympy as s\nprint(Fraction(1,3),len(list(combinations(range(4),2))),s.factorial(5))"
    )
    if not ok or text != "1/3 6 120":
        raise RuntimeError(f"Python sandbox self-check failed: {text}")
    print("[工具] Python 沙箱已验证 itertools、fractions 和 SymPy", flush=True)


class SandboxedPython(PythonInterpreter):
    def run(self, work_path, code_path, file_path):
        code = clean_code(Path(code_path).read_text())
        return sandbox(code) if code else (False, "Empty or invalid Python source")


class TextOnly:
    def convert_local(self, path, file_extension):
        return SimpleNamespace(text_content=Path(path).read_text())


registry = ToolRegistry()
registry.register_tool("run_python", SandboxedPython("run_python"))
reader = FileRead("read_file")
reader.converter = TextOnly()
registry.register_tool("read_file", reader)


def branch_files(info):
    files = {
        "problem.txt": info.task["Question"],
        "history.txt": info.workflow.language_state,
    }
    for a in info.workflow.workflow:
        if a.action["action"] == "run_python":
            files["python.txt"] = a.result["step_data"]
    return files


def local_tool(role, arg, info):
    with TemporaryDirectory(prefix="aime-branch-") as directory:
        if role == "run_python":
            return registry.execute_tool(
                role, work_path=directory, code=arg, file_path="", timeout_detected=True
            )
        if role != "read_file":
            raise ValueError(role)
        files = branch_files(info)
        if arg not in files:
            return False, "File Not Exists"
        path = Path(directory) / arg
        path.write_text(files[arg])
        return registry.execute_tool(role, file_path=str(path), file_extension=".txt")


if __name__ == "__main__":
    check_runtime()
