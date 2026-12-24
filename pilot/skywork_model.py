"""Prepare a temporary headless copy using the vLLM environment's safetensors."""

import json
from pathlib import Path

from .runtime import State

PROBES = (
    State("Compute 12 + 7."),
    State("Compute 12 + 7.").after("reasoning", r"12 + 7 = \boxed{19}"),
    State("Compute 12 + 7.").after("reasoning", r"12 + 7 = \boxed{17}"),
)


def prepare_view(src, dst):
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = src.resolve()
    cfg = json.loads((src / "config.json").read_text())
    if (cfg.get("model_type"), cfg.get("hidden_size"), cfg.get("num_hidden_layers")) != (
        "qwen3",
        4096,
        36,
    ) or "Qwen3ForSequenceClassification" not in cfg.get("architectures", []):
        raise ValueError(f"Expected Qwen3ForSequenceClassification 8B in {src}")
    if not (src / "tokenizer_config.json").exists():
        raise FileNotFoundError(f"Missing tokenizer_config.json in {src}. Run python pilot/repair_skywork.py in Conda base first.")
    dst.mkdir()
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        if (src / name).is_file():
            (dst / name).symlink_to(src / name)
    # vLLM's embed converter has no parameter named score.weight. Do not pass
    # this tensor to its weight loader, or create a second 8B checkpoint.
    index = src / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    shards = sorted(set(mapping.values())) if mapping else ["model.safetensors"]
    found = {}
    heads = 0
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {name}")
        with safe_open(src / name, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if mapping and keys != {k for k, v in mapping.items() if v == name}:
                raise ValueError(f"Shard does not match index: {name}")
            if "score.weight" in keys:
                heads += 1
                keys.remove("score.weight")
                if tuple(f.get_slice("score.weight").get_shape()) != (1, 4096):
                    raise ValueError("Expected a single linear 4096 -> 1 reward head")
                if keys:
                    save_file(
                        {k: f.get_tensor(k) for k in keys}, dst / name, metadata={"format": "pt"}
                    )
            else:
                (dst / name).symlink_to(src / name)
            found.update(dict.fromkeys(keys, name))
    if heads != 1 or not {"model.norm.weight", "model.embed_tokens.weight"} <= found.keys():
        raise ValueError("Missing reward head or Qwen3 backbone weights")
    if any(not k.startswith("model.") for k in found):
        raise ValueError("Unexpected parameters outside the Qwen3 backbone")
    if mapping:
        (dst / index.name).write_text(json.dumps({"weight_map": found}))
    cfg.update(architectures=["Qwen3ForCausalLM"], use_cache=True)
    (dst / "config.json").write_text(json.dumps(cfg))


def reference(src, out):
    """Optional short HF check. This process exits before either vLLM engine starts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            src, torch_dtype=torch.bfloat16, local_files_only=True, num_labels=1
        )
        .eval()
        .to("cuda:0")
    )
    vectors = []
    with torch.inference_mode():
        for state in PROBES:
            ids = tokenizer.apply_chat_template(
                state.reward_messages(),
                tokenize=True,
                add_generation_prompt=False,
                return_tensors="pt",
            ).to("cuda:0")
            y = model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
            pad = model.config.pad_token_id
            idx = -1 if pad is None else int((ids[0] != pad).nonzero()[-1].item())
            hidden = y.hidden_states[-1][0, idx]
            torch.testing.assert_close(
                model.score(hidden).float(), y.logits[0].float(), rtol=0.02, atol=0.1
            )
            vectors.append({"tokens": ids.shape[-1], "hidden": hidden.float().cpu().tolist()})
    out.write_text(json.dumps(vectors))


if __name__ == "__main__":
    import sys
    from importlib.metadata import version

    print("vLLM", version("vllm"), "Skywork source", sys.argv[1], flush=True)
    src, dst = map(Path, sys.argv[1:3])
    prepare_view(src, dst)
    if len(sys.argv) == 4:
        reference(src, Path(sys.argv[3]))
