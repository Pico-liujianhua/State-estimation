#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1
if [[ ! -f .venv/ready ]]; then
    py="${PYTHON:-python3}"
    "$py" -c 'import sys;assert (3,10)<=sys.version_info[:2]<=(3,13), "需要 Python 3.10 至 3.13"'
    "$py" -m venv .venv || { echo "请安装 python3-venv，或指定 PYTHON 后重试"; exit 1; }
    .venv/bin/python -m pip install -r requirements.txt
    if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
        .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
    else
        .venv/bin/python -m pip install torch==2.9.0
    fi
    touch .venv/ready
fi
case "${1:-}" in
    --check)
        .venv/bin/python studio/check.py
        QT_QPA_PLATFORM=offscreen .venv/bin/python studio/smoke.py ;;
    *) exec .venv/bin/python studio/app.py ;;
esac
