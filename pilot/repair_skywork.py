"""Repair missing Skywork tokenizer files without modifying existing files or fetching weights."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "Skywork/Skywork-Reward-V2-Qwen3-8B"
SRC = Path(
    os.environ.get("SKYWORK_DIR", "/root/autodl-tmp/Puppeteer/models/skywork-Reward-Qwen3-8B")
)
VENV = Path(os.environ.get("VLLM_VENV", "/root/autodl-tmp/pupeteer-base/.vllm-venv"))
# SHA-256 from the ModelScope repository manifest for the original V2 release.
FILES = {
    "tokenizer_config.json": "d3e08cbc53421cc90a07d40da21fbac9a912f5ffa3f08263afd04f06105b0e6f",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    "special_tokens_map.json": "45dfef44807b97f5a7f20148bc9d55e593fbf6890393b1f8b7367fb36a2b853d",
    "added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
INDEX = "model.safetensors.index.json"
SIZES = {
    f"model-{i:05d}-of-00004.safetensors": n
    for i, n in enumerate([4902257696, 4915960368, 4983068496, 335578704], 1)
}


def main():
    if not (SRC / "config.json").is_file():
        raise SystemExit(f"请检查 SKYWORK_DIR，找不到 {SRC}/config.json")
    cfg = json.loads((SRC / "config.json").read_text())
    if (
        "Qwen3ForSequenceClassification" not in cfg.get("architectures", [])
        or cfg.get("hidden_size") != 4096
        or cfg.get("num_hidden_layers") != 36
    ):
        raise SystemExit("模型配置与 Skywork V2 Qwen3 8B 不符，已停止。")
    files = FILES.copy()
    issues = []
    if not (SRC / "model.safetensors").is_file():
        for name, size in SIZES.items():
            f = SRC / name
            if not f.is_file() or f.stat().st_size != size:
                issues.append(name)
        if not issues and not (SRC / INDEX).exists():
            files[INDEX] = "45cb6e42132a89ec71bc66fa629a3808446dbb243c09047c94a554fe1f2d6e94"
    missing = []
    for name, digest in files.items():
        f = SRC / name
        if not os.path.lexists(f):
            missing.append(name)
        elif (
            not f.is_file()
            or f.stat().st_size > 20000000
            or hashlib.sha256(f.read_bytes()).hexdigest() != digest
        ):
            raise SystemExit(f"已有文件与官方版本不符或链接失效，未覆盖，请先检查 {f}")
    if missing:
        print("仅补下载", *missing, flush=True)
        if not shutil.which("modelscope"):
            raise SystemExit(
                "当前环境找不到 modelscope，请在安装了 ModelScope CLI 的环境中运行此脚本。"
            )
        with tempfile.TemporaryDirectory(dir=SRC) as temp:
            subprocess.run(
                ["modelscope", "download", REPO, *missing, "--local_dir", temp], check=True
            )
            for name in missing:
                f = Path(temp) / name
                if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != files[name]:
                    raise SystemExit(f"下载文件校验失败，未写入模型目录 {name}")
            for name in missing:
                with (SRC / name).open("xb") as out:
                    out.write((Path(temp) / name).read_bytes())
    print("分词器文件 SHA-256 校验通过。", flush=True)
    if issues:
        raise SystemExit(
            "以下权重分片缺失或大小与官方分片不符，脚本未下载权重，请检查 " + " ".join(issues)
        )
    # Load only the tokenizer in the same virtualenv used by both vLLM processes.
    subprocess.run(
        [
            "bash",
            "-ec",
            'source "$1/bin/activate" && python - "$2"',
            "check-tokenizer",
            str(VENV),
            str(SRC),
        ],
        input="""
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
msgs = [{"role":"user","content":"1+1?"},{"role":"assistant","content":"2"}]
for n in (1,2):
    ids=tok.apply_chat_template(msgs[:n],tokenize=True,add_generation_prompt=False)
    if not ids:
        raise ValueError("Empty chat template")
print("Skywork 分词器和对话模板加载成功。")
""",
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
