#!/usr/bin/env bash
# Phase 1 on one GPU: each run keeps every earlier lever and adds one.
#   bash runpod/phase1.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LEVERS=(
    ""
    "--set data.workers=4 --set data.pin_memory=true"
    "--set runtime.precision=tf32"
    "--set runtime.precision=bf16"
    "--set runtime.flash_attention=true"
    "--set runtime.compile=true"
    "--set optim.name=adamw_fused"
)

SETS=()
for lever in "${LEVERS[@]}"; do
    # Word splitting is wanted: each lever is a list of --set flags.
    # shellcheck disable=SC2206
    SETS+=($lever)
    bash "$HERE/run.sh" runpod/phase1.yaml "${SETS[@]+"${SETS[@]}"}"
done

column -s, -t < /workspace/multi-gpu-llm-lab/out/metrics/runs.csv | cut -c1-400
