"""One GPU, two local vLLM engines, four sequential Puppeteer pilot runs."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import dual
from .runtime import SKYWORK, Backend
from .skywork_model import PROBES

METHODS = ("flat", "tree_leaf", "tree", "puppeteer")


def check_backend(backend, reference=None):
    if not backend.raw_hidden:
        raise ValueError("Skywork hidden-state backend required")
    vectors, stats = [], []
    for i, state in enumerate(PROBES):
        before = backend.usage["encoder_tokens"]
        x = backend.encode(state)
        vectors.append(x)
        tokens = backend.usage["encoder_tokens"] - before
        summary = {"tokens": tokens, "norm": x.norm().item(), "dim": x.numel()}
        if reference is not None:
            expected = torch.tensor(reference[i]["hidden"])
            cosine = torch.cosine_similarity(x, expected, dim=0).item()
            error = ((x - expected).norm() / expected.norm()).item()
            summary.update(cosine=cosine, relative_error=error)
            if tokens != reference[i]["tokens"] or not (cosine >= 0.99 and error <= 0.15):
                raise ValueError(
                    f"vLLM/HF hidden mismatch at probe {i}: {summary}, "
                    f"expected tokens={reference[i]['tokens']}"
                )
        stats.append(summary)
    if torch.equal(vectors[1], vectors[2]):
        raise ValueError("Skywork returned identical features for different solutions")
    backend.call(PROBES[0], "reasoning", 7)
    print("Skywork and agent checks passed:", stats, flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "quick", "test"))
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare 3 raw features to the original Transformers RM before running",
    )
    cfg = parser.parse_args()
    os.chdir(dual.ROOT)
    run = cfg.run
    if (cfg.action == "check") != (run is None):
        parser.error("Use check without a run directory, quick/test with a directory")
    if cfg.action == "quick" and run.exists():
        parser.error(f"{run} already exists. Use a new directory.")
    if cfg.action == "test":
        for method in METHODS:
            folder = run / method
            if not (folder / "dev.json").is_file() or not (folder / "router.pt").is_file():
                parser.error(f"Missing completed quick run in {folder}")
            saved = json.loads((folder / "config.json").read_text())
            if saved["mock"] or saved["encoder"] != SKYWORK:
                parser.error(f"{folder} is not a Skywork training run")
            for split in ("math500", "aime25"):
                if (folder / f"{split}.jsonl").exists():
                    parser.error(f"Results already exist in {folder} for {split}")
    if run:
        splits = ("train", "validate", "dev") if cfg.action == "quick" else ("math500", "aime25")
        for split in splits:
            if not Path(f"pilot/data/{split}.jsonl").is_file():
                parser.error(f"Missing pilot/data/{split}.jsonl. Prepare the data first.")
    gpu = dual.devices(single=True)[0]
    models = Path(os.getenv("MODEL_DIR", "models")).resolve()
    src = Path(os.getenv("SKYWORK_DIR", models / "skywork-Reward-Qwen3-8B")).resolve()
    agent = dual.MODELS["agent"]
    for directory in (src, models / agent.split("/")[-1]):
        if not (directory / "config.json").is_file():
            parser.error(f"Missing {directory}/config.json. Check MODEL_DIR and SKYWORK_DIR.")
    os.environ.update(
        dual.endpoints(0),
        AGENT_MODEL=agent,
        EMBED_MODEL=SKYWORK,
        EMBED_DIM="4096",
        PILOT_GPUS=gpu,
        CUDA_VISIBLE_DEVICES=gpu,
        HF_HUB_OFFLINE="1",
    )
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    with TemporaryDirectory(prefix=".skywork-", dir=models) as temp:
        view = Path(temp) / "backbone"
        ref = Path(temp) / "reference.json"
        os.environ["SKYWORK_BACKBONE"] = str(view)
        prepare = ["bash", "pilot/serve.sh", "--prepare-skywork", str(src), str(view)]
        if cfg.verify:
            prepare.append(str(ref))
        subprocess.run(prepare, check=True)

        def job():
            stats = check_backend(
                Backend(max_tokens=32), json.loads(ref.read_text()) if cfg.verify else None
            )
            if run:
                action = "quick" if cfg.action == "quick" else "quick-test"
                subprocess.run(["bash", "pilot/run.sh", action, str(run), "serial"], check=True)
                (run / f"{action}-skywork.json").write_text(
                    json.dumps(
                        {
                            "source": str(src),
                            "encoder": SKYWORK,
                            "verified": cfg.verify,
                            "probes": stats,
                        },
                        indent=2,
                    )
                    + "\n"
                )

        dual.serve(single=True, job=job, models={"embed": SKYWORK, "agent": agent})


if __name__ == "__main__":
    main()
