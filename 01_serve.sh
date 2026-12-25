#!/usr/bin/env bash
# This terminal owns both vLLM processes.
set -eo pipefail
cd "$(dirname "$0")"
[[ -f pilot/skywork.py ]] || { echo "请把两个脚本放在 Skywork-Pilot 目录，与 pilot/ 同级。" >&2; exit 2; }
mkdir -p logs
label=vllm
if [[ "${PUPPETEER_BUDGET:-}" == 1 ]]; then label=budget-vllm; fi
log="logs/$label-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "服务日志 $PWD/$log"
exec > >(tee -a "$log") 2>&1
unset PYTHONHOME PYTHONPATH VLLM_BIN VLLM_PYTHON
if [[ -r comparison/env.sh ]]; then
    source comparison/env.sh
else
    export VLLM_VENV="${VLLM_VENV:-/root/autodl-tmp/pupeteer-base/.vllm-venv}"
fi
export MODEL_DIR="${MODEL_DIR:-/root/autodl-tmp/Puppeteer/models}"
export SKYWORK_DIR="${SKYWORK_DIR:-$MODEL_DIR/skywork-Reward-Qwen3-8B}"
export PILOT_GPUS="${PILOT_GPUS:-0}"
export CUDA_VISIBLE_DEVICES="$PILOT_GPUS"
export EMBED_MEM="${EMBED_MEM:-0.55}" AGENT_MEM="${AGENT_MEM:-0.35}" CONTEXT="${CONTEXT:-10240}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
if [[ ! -r "$VLLM_VENV/bin/activate" || ! -x "$VLLM_VENV/bin/vllm" ]]; then
    echo "vLLM 环境尚未安装完整：$VLLM_VENV" >&2
    echo "请检查 bash 00_setup.sh 的首个报错。可用 bash 00_setup.sh vllm 单独安装推理环境。" >&2
    exit 2
fi
source "$VLLM_VENV/bin/activate"
echo "[服务] $(command -v python)  GPU $PILOT_GPUS"
exec "$VLLM_VENV/bin/python" -u - "$@" <<'PY'
import argparse
import fcntl
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from importlib.metadata import version
from pilot import dual
from pilot.runtime import Backend, SKYWORK
from pilot.skywork import check_backend

parser = argparse.ArgumentParser(prog="01_serve.sh")
parser.add_argument("--no-verify", action="store_true", help="Skip the Transformers reference only")
verify = not parser.parse_args().no_verify
dual.devices(single=True)
names = {"embed": SKYWORK, "agent": dual.MODELS["agent"]}
urls = dual.endpoints(0)
os.environ.update(urls, AGENT_MODEL=names["agent"], EMBED_MODEL=SKYWORK, EMBED_DIM="4096")
models = Path(os.environ["MODEL_DIR"]).resolve()
src = Path(os.environ["SKYWORK_DIR"]).resolve()
agent = models / names["agent"].split("/")[-1]
aligned = os.getenv("PUPPETEER_ALIGNED") == "1"
budget = os.getenv("PUPPETEER_BUDGET") == "1"
prefix = "logs/budget" if budget else "logs/aligned" if aligned else "logs/skywork"
marker = Path(prefix + "-ready.json")
lock = Path(prefix + "-server.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("已有服务脚本运行，请勿重复启动。")
marker.unlink(missing_ok=True)
for kind in names:
    port = dual.port(0, kind)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError as e:
            sys.exit(f"端口 {port} 不可用，请先检查旧服务。{e}")
for path in (src, agent):
    if not (path / "config.json").is_file():
        sys.exit(f"找不到 {path}/config.json，请检查模型路径。")
    index = path / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["model.safetensors"]
    missing = [f for f in shards if not (path / f).is_file()]
    if missing:
        sys.exit(f"{path} 缺少完整权重，请先完成下载。不能把 .incomplete 文件直接改名。\n" + "\n".join(missing))
if not (src / "tokenizer_config.json").is_file():
    sys.exit(f"缺少 {src}/tokenizer_config.json")

with tempfile.TemporaryDirectory(prefix=".skywork-", dir=models) as temp:
    view = Path(temp) / "backbone"
    ref = Path(temp) / "ref.json"
    os.environ["SKYWORK_BACKBONE"] = str(view)
    cmd = [sys.executable, "-m", "pilot.skywork_model", str(src), str(view)]
    if verify:
        cmd.append(str(ref))
    print("[服务] 正在准备 Skywork 主干" + ("并计算校验向量" if verify else ""))
    # The reference process exits and releases CUDA memory before the engines start.
    prepared = subprocess.run(cmd)
    if prepared.returncode:
        sys.exit(prepared.returncode)

    def keep_serving():
        stats = check_backend(Backend(max_tokens=32), json.loads(ref.read_text()) if verify else None)
        metadata = dict(pid=os.getpid(), source=str(src), encoder=SKYWORK, agent=names["agent"],
                        verified=verify, probes=stats, endpoints=urls,
                        context=int(os.environ["CONTEXT"]), vllm=version("vllm"))
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2) + "\n")
        tmp.replace(marker)
        script = "06_run.sh" if budget else "04_run.sh" if aligned else "02_run.sh"
        print(f"\n=== SKYWORK READY ===  现在可在终端二执行 bash {script} full")
        print("保持本终端运行。完成全部实验后按 Ctrl+C 关闭两个服务。")
        failures = 0
        while True:
            time.sleep(15)
            ok = all(dual.ready(urls[k.upper()+"_URL"], v) for k, v in names.items())
            failures = 0 if ok else failures + 1
            if failures >= 4:
                sys.exit("连续四次服务检查失败，请检查本终端日志。")

    try:
        dual.serve(single=True, job=keep_serving, models=names)
    finally:
        marker.unlink(missing_ok=True)
PY
