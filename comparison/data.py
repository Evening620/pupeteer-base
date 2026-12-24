"""Use only MATH-500 and AIME25. Never read MATH-lighteval or pilot dev splits."""

import hashlib
import random
import re
import subprocess
from functools import lru_cache

from pilot.data import BASE, FILES, grade, read

# Also accept exactly the canonical pilot exports if raw files are no longer present.
EXPORTS = {
    "math500": "4594b3c064991e94a9661edd0c457da82cdd7e25386f836494635e0ce3894f80",
    "aime25": "0b92bf3308f0b9af78d53c8569fe19b984eaf3137ee2e613f10cb76bc390a1dd",
}


def load_split(name, download=False):
    file = name + ".jsonl"
    repo, _, remote, checksum = FILES[file]
    raw = BASE / "raw" / file
    ms = BASE / "ms" / name / remote
    exported = BASE / "data" / file
    if download and not any(p.exists() for p in (raw, ms, exported)):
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
    for path, digest in [(raw, checksum), (ms, checksum), (exported, EXPORTS[name])]:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            break
    else:
        raise ValueError(
            f"{file} missing or checksum mismatch. Check {raw}, {ms} or {exported}"
        )
    rows = []
    for i, r in enumerate(read(path)):
        problem = r["problem"].strip()
        uid = hashlib.sha256("".join(problem.split()).encode()).hexdigest()
        rows.append(
            {
                "id": f"{name}-{i}",
                "problem": problem,
                "hash": uid,
                "answer": str(r["answer"]).strip(),
            }
        )
    if len(rows) != {"aime25": 30, "math500": 500}[name] or not all(
        r["answer"] and r["problem"] for r in rows
    ):
        raise ValueError(name)
    return rows


def datasets(seed, download=False):
    math, aime = (load_split(n, download) for n in EXPORTS)
    if len({r["hash"] for r in math + aime}) != 530:
        raise ValueError("Duplicate problem across source files")
    return random.Random(seed).sample(math, 100), aime


def integer(answer):
    return str(int(answer)) if re.fullmatch("[0-9]{1,3}", answer) else ""


@lru_cache(maxsize=16384)
def correct(answer, gold, aime=False, problem=""):
    if aime:
        return integer(answer) == str(int(gold))
    if not answer or len(answer) > 1024:
        return False

    # A percentage requested as a number may be boxed with a trailing percent unit.
    def plain(s):
        return re.sub(r"\s*\\?%$", "", s.strip())

    if "percent" in problem.lower() and plain(answer) == plain(gold):
        return True
    return grade(answer, gold)


if __name__ == "__main__":
    train, test = datasets(2025, download=True)
    print("Verified MATH-500 sample", len(train), "AIME25", len(test))
