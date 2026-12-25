#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source comparison/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PUPPETEER_ALIGNED=1
comparison_python
if [[ "${1:-}" == status ]]; then
    shift
    suffix=full-7
    if [[ "${1:-}" == --web ]]; then suffix=web-full-7; shift; fi
    dir="runs/fair-v3-$suffix"
    for prefix in fair-v3-pair-t0.7 fair-v3-pair fair-v3 aligned-v3 aligned-v2 aligned; do
        if [[ -f "runs/$prefix-$suffix/config.json" ]]; then dir="runs/$prefix-$suffix"; break; fi
    done
    exec "$EXP_PYTHON" -m comparison.status "${1:-$dir}"
fi
mkdir -p logs
log="logs/aligned-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "[实验] $EXP_PYTHON  日志 $log"
if [[ "${1:-}" == legacy || "${1:-}" == v2 || "${1:-}" == v3 || "${1:-}" == budget-v3 || "${1:-}" == budget-v2 ]]; then
    version="$1"
    # Resume with the exact old sources. Do not bypass the manifest checks or
    # switch branches in a workspace that may be serving a second GPU.
    shift
    mkdir -p runs
    "$EXP_PYTHON" - "$version" "$@" <<'PY' 2>&1 | tee -a "$log"
import subprocess, sys, tempfile, zipfile
from pathlib import Path

rev = "32185d0f0f762c194804a296131f5a97086fd78e"
version = sys.argv[1]
if version in ("v3", "budget-v3"):
    rev = "bd00941c86506d4c33bca922b8d8e29a3780c0b0"
elif version != "legacy":
    rev = "90048b7b070e1010414b17b637d80dca43369c34"
module = "budget" if version.startswith("budget-") else "aligned"
args = sys.argv[2:]
for i, arg in enumerate(args):
    if arg == "--run" and i+1 < len(args):
        args[i+1] = str(Path(args[i+1]).resolve())
    elif arg.startswith("--run="):
        args[i] = "--run=" + str(Path(arg[6:]).resolve())
if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"]).returncode:
    sys.exit(f"旧版本 {rev[:7]} 不在本地 Git 历史中，请先取回该提交再续跑。")
with tempfile.TemporaryDirectory(prefix="aligned-legacy-") as tmp:
    root = Path(tmp)
    archive = root / "source.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), rev,
                    "aligned", "comparison", "pilot", "puppeteer", *(["budget"] if version!="legacy" else [])], check=True)
    with zipfile.ZipFile(archive) as files:
        files.extractall(root)
    for folder in ("logs", "runs", "pilot/data", "pilot/raw", "pilot/ms"):
        (root / folder).symlink_to(Path.cwd() / folder, target_is_directory=True)
    sys.exit(subprocess.call([sys.executable, "-m", module, *args], cwd=root))
PY
    exit 0
fi
"$EXP_PYTHON" -m aligned "$@" 2>&1 | tee -a "$log"
