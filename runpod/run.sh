#!/usr/bin/env bash
# Runs on a fresh Runpod pod: [NPROC=N] bash runpod/run.sh runpod/<name>.yaml [--set key=value ...]
set -euo pipefail

CONFIG="${1:?usage: run.sh runpod/<name>.yaml [--set key=value ...]}"
shift
REPO=/workspace/multi-gpu-llm-lab

if [ ! -d "$REPO" ]; then
    git clone https://github.com/loubetpaul/multi-gpu-llm-lab.git "$REPO"
fi
cd "$REPO"

pip install -q uv
uv sync

if [ ! -f data/train.bin ]; then
    mkdir -p data
    curl -sfL -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
    uv run mgll prepare data/input.txt
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# NPROC=N runs N DDP ranks, one per GPU; unset runs the bare single-process loop.
if [ -n "${NPROC:-}" ]; then
    uv run torchrun --standalone --nproc_per_node="$NPROC" --no-python \
        mgll train --config "$CONFIG" --set runtime.ddp=true "$@"
else
    uv run mgll train --config "$CONFIG" "$@"
fi
