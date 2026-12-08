#!/usr/bin/env bash
# Runs on a fresh Runpod pod: bash runpod/run.sh runpod/<name>.yaml
set -euo pipefail

CONFIG="${1:?usage: run.sh runpod/<name>.yaml}"
REPO=/workspace/multi-gpu-llm-lab

if [ ! -d "$REPO" ]; then
    git clone https://github.com/loubetpaul/multi-gpu-llm-lab.git "$REPO"
fi
cd "$REPO"

pip install -q uv
uv sync
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run mgll train --config "$CONFIG"
