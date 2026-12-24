"""Read committed routing CSVs during or after a run. No ML dependencies required."""

import argparse
import csv
import json
from pathlib import Path


def display(run):
    manifest = run / "config.json"
    if not manifest.exists():
        raise SystemExit(f"尚未生成 {manifest}，请检查运行目录和服务状态。")
    cfg = json.loads(manifest.read_text())
    print(f"{run}  mode={cfg['mode']}  每组最近至多 5 题的路由统计")
    for split, ids in cfg["splits"].items():
        if not ids:
            continue
        print(f"\n{split}  correct 为已完成题目累计答对数")
        print(
            f"{'method':22} {'done':>6} {'correct':>7} {'H':>8} {'pmax':>8} {'root_H':>8} {'root_max':>8} {'top_agent':>13} {'share':>7} {'paths':>6} {'top_path':>9}"
        )
        for method in cfg["methods"]:
            path = run / method / f"{split}-routing.csv"
            if not path.exists():
                print(f"{method:22} {'0/' + str(len(ids)):>6}")
                continue
            with path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            last = rows[-1]
            done = f"{len(rows)}/{len(ids)}"
            print(
                f"{method:22} {done:>6} {sum(int(r['ok']) for r in rows):>7} "
                f"{float(last['last5_mean_entropy']):8.5f} {float(last['last5_mean_pmax']):8.5f} "
                f"{float(last['last5_root_entropy']):8.5f} {float(last['last5_root_pmax']):8.5f} "
                f"{last['last5_dominant_agent']:>13} {float(last['last5_dominant_agent_share']):7.1%} "
                f"{last['last5_unique_paths']:>6} {float(last['last5_dominant_path_share']):9.1%}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("runs/aime4-full-7"))
    display(parser.parse_args().run)
