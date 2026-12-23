"""Pinned public data. Only the train split supplies discovery, validation and dev."""

import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

BASE = Path(__file__).parent
FILES = {
    "math500.jsonl": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "test.jsonl",
        "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    ),
    "aime25.jsonl": (
        "math-ai/aime25",
        "563bb8404243c5f09de6ec262f2db674fe5bce9b",
        "test.jsonl",
        "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
    ),
    "train.parquet": (
        "SevenAIGmbH/MATH-lighteval",
        "0530c78699ea5e8eb5530600900e1f328b48acad",
        "data/train-00000-of-00001.parquet",
        "eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933",
    ),
}


def boxed(text):
    """Last box, including nested LaTeX braces. Never fall back to an arbitrary number."""
    hits = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not hits:
        return ""
    start = hits[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i - 1] == "\\":
            continue
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return text[start:i].strip()
    return ""


def grade(answer, gold, aime=False):
    if not answer:
        return False
    if aime:
        return bool(re.fullmatch(r"[0-9]{1,3}", answer)) and int(answer) == int(gold)
    if answer == gold:
        return True
    from math_verify import LatexExtractionConfig, parse, verify

    opts = {"extraction_config": [LatexExtractionConfig()], "fallback_mode": "no_fallback"}
    a, b = (parse("$" + x + "$", **opts) for x in (gold, answer))
    return bool(a and b and verify(a, b))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(modelscope=False):
    import pyarrow.parquet as pq

    raw, out = BASE / "raw", BASE / "data"
    raw.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    sources = FILES.copy()
    if modelscope:
        sources = {
            k: (
                "AI-ModelScope/MATH-lighteval" if k == "train.parquet" else v[0],
                "master",
                v[2],
                v[3],
            )
            for k, v in FILES.items()
        }
    for name, (repo, rev, remote, digest) in sources.items():
        path = raw / name
        if modelscope:
            source = BASE / "ms" / ("math" if name == "train.parquet" else path.stem) / remote
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected ModelScope file: {source}")
            if not path.exists():
                path.write_bytes(content)
        elif not path.exists():
            with urlopen(
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote}", timeout=120
            ) as r:
                content = r.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Download checksum mismatch: {repo}")
            path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected file: {path}")
    rows = {
        "math500": read(raw / "math500.jsonl"),
        "aime25": read(raw / "aime25.jsonl"),
        "math": pq.read_table(raw / "train.parquet").to_pylist(),
    }
    seen, splits, skipped = set(), {}, []
    for name, items in rows.items():
        clean = []
        for i, row in enumerate(items):
            q = row["problem"].strip()
            uid = hashlib.sha256("".join(q.split()).encode()).hexdigest()
            gold = boxed(row["solution"]) if name == "math" else str(row["answer"]).strip()
            if not gold or uid in seen:
                skipped.append((name, i, "duplicate" if uid in seen else "no_box"))
                continue
            seen.add(uid)
            clean.append({"id": f"{name}-{i}", "problem": q, "answer": gold, "hash": uid})
        splits[name] = clean
    if len(splits["math500"]) != 500 or len(splits["aime25"]) != 30:
        raise ValueError("Invalid evaluation set")
    pool = splits.pop("math")
    random.Random(2025).shuffle(pool)
    splits.update(validate=pool[:500], dev=pool[500:1000], train=pool[1000:])
    for name, rows in splits.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "sources": sources,
        "source": "modelscope" if modelscope else "huggingface",
        "counts": {k: len(v) for k, v in splits.items()},
        "skipped": skipped,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest["counts"], "excluded:", len(skipped))


if __name__ == "__main__":
    prepare()
