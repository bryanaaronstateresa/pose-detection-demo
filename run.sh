#!/usr/bin/env bash
# One-command launcher for the TERMINAL version on Linux or macOS.
# Robust to folder renames/moves: uses the venv's python directly (not `activate`),
# and reinstalls if dependencies are missing.
#
# Usage:  ./run.sh              (webcam)
#         ./run.sh sample.mp4   (a video file)
set -e
cd "$(dirname "$0")"

PY=venv/bin/python

if [ ! -x "$PY" ]; then
    echo "[setup] creating virtual environment..."
    python3 -m venv venv
fi

if ! "$PY" -c "import torch, ultralytics, flask" 2>/dev/null; then
    echo "[setup] installing dependencies (first run only)..."
    "$PY" -m pip install --upgrade pip
    if [ "$(uname)" = "Darwin" ]; then
        # macOS: default wheel = Apple Silicon (MPS) GPU support / CPU on Intel
        "$PY" -m pip install torch torchvision
    else
        # Linux: CPU build (add your CUDA wheel manually for an NVIDIA GPU)
        "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    fi
    "$PY" -m pip install -r requirements.txt
fi

echo "[check] device:"
"$PY" -c "import core; print('  running on:', core.DEVICE)"

echo "[run] starting detector..."
"$PY" detect.py "$@"
