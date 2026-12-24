"""Use Puppeteer's tool dispatch and text handling with isolated execution on AutoDL."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pydantic_monty import Monty, MontyError

from puppeteer.tools.base.register import ToolRegistry
from puppeteer.tools.code_interpreter import PythonInterpreter
from puppeteer.tools.file_read import FileRead


class SandboxedPython(PythonInterpreter):
    def run(self, work_path, code_path, file_path):
        parts = []

        def capture(_, part):
            if len(parts) < 1024:
                parts.append(part[:5000])

        try:
            Monty(Path(code_path).read_text()).run(
                limits={
                    "max_duration_secs": 10,
                    "max_memory": 32_000_000,
                    "max_recursion_depth": 150,
                    "max_allocations": 2_000_000,
                },
                print_callback=capture,
            )
            return True, "".join(parts)[:5000]
        except (MontyError, ValueError, OverflowError, RecursionError) as exc:
            return False, str(exc)[:5000]


class TextOnly:
    def convert_local(self, path, file_extension):
        return SimpleNamespace(text_content=Path(path).read_text())


registry = ToolRegistry()
registry.register_tool("run_python", SandboxedPython("run_python"))
reader = FileRead("read_file")
reader.converter = TextOnly()
registry.register_tool("read_file", reader)


def local_tool(role, arg, info):
    with TemporaryDirectory(prefix="aime-branch-") as directory:
        if role == "run_python":
            return registry.execute_tool(
                role, work_path=directory, code=arg, file_path="", timeout_detected=True
            )
        if role != "read_file":
            raise ValueError(role)
        files = {
            "problem.txt": info.task["Question"],
            "history.txt": info.workflow.language_state,
        }
        for a in info.workflow.workflow:
            if a.action["action"] == "run_python":
                files["python.txt"] = a.result["step_data"]
        if arg not in files:
            return False, "File Not Exists"
        path = Path(directory) / arg
        path.write_text(files[arg])
        return registry.execute_tool(role, file_path=str(path), file_extension=".txt")
