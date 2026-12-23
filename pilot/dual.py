"""Service launcher for two independent GPUs. Uses only the Python standard library."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"embed": "Qwen/Qwen3-Embedding-8B", "agent": "Qwen/Qwen3-4B-Instruct-2507"}


def port(lane, kind):
    return 8100 + lane * 100 + int(kind == "embed")


def endpoints(lane):
    return {k.upper() + "_URL": f"http://127.0.0.1:{port(lane, k)}/v1" for k in MODELS}


def ready(url, model):
    try:
        with urlopen(url + "/models", timeout=3) as r:
            return any(m["id"] == model for m in json.load(r)["data"])
    except (OSError, ValueError, KeyError):
        return False


def configuration(lane, gpu, kind):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, SERVE_PORT=str(port(lane, kind)))
    env.setdefault("CONTEXT", "10240")
    fraction = os.getenv(kind.upper() + "_MEM", "0.55" if kind == "embed" else "0.35")
    cmd = [
        "bash",
        "pilot/serve.sh",
        kind,
        "--gpu-memory-utilization",
        fraction,
        "--enforce-eager",
        "--max-num-seqs",
        "1" if kind == "embed" else "2",
    ]
    return cmd, env


def serve():
    gpus = os.getenv("PILOT_GPUS", os.getenv("CUDA_VISIBLE_DEVICES", "0,1")).split(",")
    gpus = [g.strip() for g in gpus]
    if len(gpus) != 2 or len(set(gpus)) != 2 or not all(gpus):
        raise SystemExit("Set PILOT_GPUS to two distinct visible devices, e.g. 0,1")
    fractions = [float(os.getenv("EMBED_MEM", ".55")), float(os.getenv("AGENT_MEM", ".35"))]
    if not min(fractions) > 0 or sum(fractions) >= 1:
        raise SystemExit("Require positive EMBED_MEM and AGENT_MEM with sum below 1")
    for lane in range(2):
        for kind in MODELS:
            with socket.socket() as s:
                s.bind(("127.0.0.1", port(lane, kind)))
    children = []

    def check():
        for proc, label in children:
            if proc.poll() is not None:
                raise SystemExit(
                    f"{label} stopped, return code {proc.returncode}. Check vLLM logs."
                )

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        # Start both encoders first so each engine profiles memory on a stable GPU.
        for kind, model in MODELS.items():
            for lane, gpu in enumerate(gpus):
                cmd, env = configuration(lane, gpu, kind)
                label = f"GPU {gpu} {kind} port {env['SERVE_PORT']}"
                print("Starting", label, flush=True)
                children.append(
                    (subprocess.Popen(cmd, env=env, cwd=ROOT, start_new_session=True), label)
                )
            deadline = time.monotonic() + int(os.getenv("STARTUP_TIMEOUT", "900"))
            while not all(ready(endpoints(i)[kind.upper() + "_URL"], model) for i in range(2)):
                check()
                if time.monotonic() > deadline:
                    raise SystemExit(f"{kind} startup timeout")
                time.sleep(2)
        print(
            "BOTH GPUS READY. Keep this terminal open. Ctrl+C stops the four services.", flush=True
        )
        while True:
            check()
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        for proc, _ in children:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for proc, _ in children:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def check_endpoints():
    for lane in range(2):
        for kind, model in MODELS.items():
            key = kind.upper() + "_URL"
            url = endpoints(lane)[key]
            if not ready(url, model):
                raise SystemExit(f"Missing {model} at {url}. Wait for BOTH GPUS READY.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve", "check", "urls"])
    parser.add_argument("lane", type=int, choices=[0, 1], nargs="?")
    cfg = parser.parse_args()
    if cfg.command == "serve":
        serve()
    elif cfg.command == "check":
        check_endpoints()
    elif cfg.lane is not None:
        print(*endpoints(cfg.lane).values())
    else:
        parser.error("urls needs lane 0 or 1")
