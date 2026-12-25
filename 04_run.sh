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
    dir="runs/aligned-v2-$suffix"
    if [[ ! -f "$dir/config.json" && -f "runs/aligned-$suffix/config.json" ]]; then dir="runs/aligned-$suffix"; fi
    exec "$EXP_PYTHON" -m comparison.status "${1:-$dir}"
fi
mkdir -p logs
log="logs/aligned-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "[实验] $EXP_PYTHON  日志 $log"
if [[ "${1:-}" == legacy ]]; then
    # Resume with the exact old sources. Do not bypass the manifest checks or
    # switch branches in a workspace that may be serving a second GPU.
    shift
    mkdir -p runs
    "$EXP_PYTHON" - "$@" <<'PY' 2>&1 | tee -a "$log"
import subprocess, sys, tempfile, zipfile
from pathlib import Path

rev = "32185d0f0f762c194804a296131f5a97086fd78e"
args = sys.argv[1:]
for i, arg in enumerate(args):
    if arg == "--run" and i+1 < len(args):
        args[i+1] = str(Path(args[i+1]).resolve())
    elif arg.startswith("--run="):
        args[i] = "--run=" + str(Path(arg[6:]).resolve())
if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"]).returncode:
    sys.exit("旧版本 32185d0 不在本地 Git 历史中，请先取回该提交再续跑。")
with tempfile.TemporaryDirectory(prefix="aligned-legacy-") as tmp:
    root = Path(tmp)
    archive = root / "source.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), rev,
                    "aligned", "comparison", "pilot", "puppeteer"], check=True)
    with zipfile.ZipFile(archive) as files:
        files.extractall(root)
    for folder in ("logs", "runs", "pilot/data", "pilot/raw", "pilot/ms"):
        (root / folder).symlink_to(Path.cwd() / folder, target_is_directory=True)
    sys.exit(subprocess.call([sys.executable, "-m", "aligned", *args], cwd=root))
PY
    exit 0
fi
"$EXP_PYTHON" -m aligned "$@" 2>&1 | tee -a "$log"
