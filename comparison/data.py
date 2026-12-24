"""Pinned AIME 2024 training and AIME 2025 evaluation data."""

import hashlib
import random
import re
import subprocess

from pilot.data import BASE, FILES, boxed, read

TRAIN = "aime24"
TEST = "aime25"
SOURCES = {
    TRAIN: (
        "math-ai/aime24",
        "test-00000-of-00001.parquet",
        "2602156eb2a0ab64393dc46617a3bfee3451ae3c985a7ea6ac2b55436e094a38",
    ),
    TEST: (FILES["aime25.jsonl"][0], *FILES["aime25.jsonl"][2:]),
}
# Accept the existing pilot export without re-downloading the 2025 split.
EXPORT_25 = "0b92bf3308f0b9af78d53c8569fe19b984eaf3137ee2e613f10cb76bc390a1dd"


def integer(answer):
    return str(int(answer)) if re.fullmatch("[0-9]{1,3}", answer) else ""


def correct(answer, gold):
    return bool(integer(answer)) and integer(answer) == integer(gold)


def source_file(name, download):
    repo, remote, checksum = SOURCES[name]
    ms = BASE / "ms" / name / remote
    raw = BASE / "raw" / (name + ms.suffix)
    candidates = [(raw, checksum), (ms, checksum)]
    if name == TEST:
        candidates.append((BASE / "data" / "aime25.jsonl", EXPORT_25))
    if download and not any(p.exists() for p, _ in candidates):
        print(f"Downloading {repo}/{remote}", flush=True)
        subprocess.run(
            [
                "modelscope",
                "download",
                repo,
                remote,
                "--repo-type",
                "dataset",
                "--local-dir",
                str(ms.parent),
            ],
            check=True,
        )
    for path, digest in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    raise ValueError(
        f"{name} missing or checksum mismatch. Check {raw} or {ms}, then run bash 00_setup.sh client"
    )


def load_split(name, download=False):
    path = source_file(name, download)
    if name == TRAIN:
        import pyarrow.parquet as pq

        records = (
            pq.ParquetFile(path)
            .read(columns=["problem", "solution", "url"])
            .to_pylist()
        )
    else:
        records = read(path)
    rows = []
    for i, r in enumerate(records):
        problem = r["problem"].strip()
        if name == TRAIN:
            # Rows in the source file are sorted lexicographically (1,10,11,...).
            match = re.search(r"/2024_AIME_(II?)_Problems/Problem_(\d+)$", r["url"])
            if not match:
                raise ValueError(f"Unexpected AIME24 source at row {i}")
            qid = f"aime24-{match[1]}-{int(match[2]):02d}"
            answer = integer(boxed(r["solution"]))
        else:
            qid = f"aime25-{i}"
            answer = integer(str(r["answer"]).strip())
        if not problem or not answer:
            raise ValueError(f"Invalid problem or integer label for {qid}")
        uid = hashlib.sha256("".join(problem.split()).encode()).hexdigest()
        rows.append({"id": qid, "problem": problem, "hash": uid, "answer": answer})
    if len(rows) != 30:
        raise ValueError(f"Expected 30 problems in {name}")
    if name == TRAIN and {r["id"] for r in rows} != {
        f"aime24-{paper}-{i:02d}" for paper in ("I", "II") for i in range(1, 16)
    }:
        raise ValueError("Expected all 15 problems from each AIME 2024 paper")
    return rows


def datasets(seed, download=False):
    train = load_split(TRAIN, download)
    test = load_split(TEST, download)
    if len({r["hash"] for r in train + test}) != 60:
        raise ValueError("Duplicate problem within or across AIME splits")
    random.Random(seed).shuffle(train)
    return train, test


if __name__ == "__main__":
    train, test = datasets(2025, download=True)
    print("Verified AIME24 train", len(train), "AIME25 test", len(test))
