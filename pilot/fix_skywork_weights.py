"""Find exact Skywork V2 Qwen3 8B weight shards and fetch only missing ones on request."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = "Skywork/Skywork-Reward-V2-Qwen3-8B"
SRC = Path(
    os.environ.get("SKYWORK_DIR", "/root/autodl-tmp/Puppeteer/models/skywork-Reward-Qwen3-8B")
).resolve()
# Official ModelScope repository manifest, standard 4-shard release.
SHARDS = {
    "model-00001-of-00004.safetensors": (
        4902257696,
        "fe54f1141f7deb128b84e72d01cc2c603d1b1764643b0e2c5b8be8b4450ebd6b",
    ),
    "model-00002-of-00004.safetensors": (
        4915960368,
        "6b88b9cab1a275efabff061e7b09502cfa802a4c72d6d3aa2abd996fbf90d7a9",
    ),
    "model-00003-of-00004.safetensors": (
        4983068496,
        "7d6d5ef28fffa1d34350454bb74242969dd96118e74ac273f883d7825818f08c",
    ),
    "model-00004-of-00004.safetensors": (
        335578704,
        "4b96921e39bec3d0273ae8bca40fe12ddecd4877272bb491f4e7eb13afd35400",
    ),
}


def matches(path, name):
    size, digest = SHARDS[name]
    if not path.is_file() or path.stat().st_size != size:
        return False
    print("校验 SHA-256", path, flush=True)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == digest


def candidates(roots, wanted):
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for folder, dirs, files in os.walk(root):
            dirs[:] = [
                n
                for n in dirs
                if n not in (".git", ".vllm-venv", ".pilot-venv", "runs")
                and not n.startswith(".skywork-")
            ]
            for name in wanted.intersection(files):
                p = Path(folder) / name
                if p not in seen:
                    seen.add(p)
                    yield p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Allow ModelScope to fetch missing shards"
    )
    parser.add_argument("--search", type=Path, action="append", default=[])
    args = parser.parse_args()
    index = SRC / "model.safetensors.index.json"
    if not index.is_file() or set(json.loads(index.read_text())["weight_map"].values()) != set(
        SHARDS
    ):
        raise SystemExit(f"请先检查官方四分片索引 {index}")
    print("目标目录", SRC, flush=True)
    wanted, conflicts = set(), []
    for name in SHARDS:
        f = SRC / name
        if not os.path.lexists(f):
            wanted.add(name)
            print("目标目录缺少", name)
        elif not matches(f, name):
            conflicts.append(str(f))
    if conflicts:
        raise SystemExit("以下文件校验失败或链接失效，未覆盖，请检查\n" + "\n".join(conflicts))
    if wanted and (SRC / "model.safetensors").is_file():
        raise SystemExit(
            "目录中已有单文件 model.safetensors，可能与四分片索引不匹配。请先核对权重布局，未下载。"
        )
    roots = [
        SRC.parent,
        Path("/root/autodl-tmp/Puppeteer"),
        Path("/root/autodl-tmp/pupeteer-base"),
        Path.home() / ".cache/modelscope/hub",
        Path.home() / ".cache/huggingface/hub",
        *args.search,
    ]
    for p in candidates(roots, wanted.copy()):
        if not wanted:
            break
        if p.name in wanted and matches(p, p.name):
            (SRC / p.name).symlink_to(p.resolve())
            print("复用已有权重", p, flush=True)
            wanted.remove(p.name)
    remaining = sum(SHARDS[n][0] for n in wanted)
    if wanted:
        print("仍缺少", *sorted(wanted), f"合计 {remaining / 1e9:.2f} GB", flush=True)
        if not args.download:
            raise SystemExit("尚未下载。加 --download 可从 ModelScope 补齐。")
        if not shutil.which("modelscope"):
            raise SystemExit("当前环境找不到 modelscope 命令")
        if shutil.disk_usage(SRC).free < remaining:
            raise SystemExit("剩余磁盘空间不足，请先检查 df -h")
        # Stage on the same filesystem. Keep partial downloads for the next attempt.
        stage = SRC / ".skywork-repair"
        stage.mkdir(exist_ok=True)
        for name in sorted(wanted):
            f = stage / name
            if not matches(f, name):
                subprocess.run(
                    ["modelscope", "download", REPO, name, "--local_dir", str(stage)], check=True
                )
                if not matches(f, name):
                    raise SystemExit(f"下载校验未通过，请检查 {f}")
            os.link(f, SRC / name, follow_symlinks=True)
    print("Skywork 四个权重分片均已通过 SHA-256 校验。", flush=True)


if __name__ == "__main__":
    main()
