#!/usr/bin/env bash
# Phase 2 on a 2-GPU pod: bash runpod/phase2.sh
# A failed run (an OOM, say) is logged and the grid goes on.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=/workspace/multi-gpu-llm-lab/out/metrics

# run <label> <nproc: 0 bare, 1 or 2 DDP ranks> [--set key=value ...]
run() {
    local label=$1 nproc=$2
    shift 2
    local launch=()
    if [ "$nproc" -gt 0 ]; then launch=(env NPROC="$nproc"); fi
    "${launch[@]+"${launch[@]}"}" bash "$HERE/run.sh" runpod/phase2.yaml --set metrics.run_id="$label" "$@" \
        || echo "FAILED $label"
}

# The first call clones, syncs and prepares the data; the later ones skip it.
run warmup-install 0 --set optim.max_steps=1
mkdir -p "$OUT"
nvidia-smi topo -m > "$OUT/topo.txt"

# 1. Does the dataloader cost anything once everything else is fast? Worst (mb 4) and best (mb 32) case.
for mb in 4 32; do
    run "data-on-mb$mb" 0 --set optim.micro_batch=$mb
    run "data-off-mb$mb" 0 --set optim.micro_batch=$mb --set data.workers=0 --set data.pin_memory=false
done

# 2. Micro-batch grid. bare mb 4 and 32 are the data-on runs above.
#    Correctness: mgll compare data-on-mb32 ddp2-mb16 (same global batch of 32).
for mb in 4 8 16 32; do
    if [ "$mb" = 8 ] || [ "$mb" = 16 ]; then run "bare-mb$mb" 0 --set optim.micro_batch=$mb; fi
    run "ddp1-mb$mb" 1 --set optim.micro_batch=$mb
    run "ddp2-mb$mb" 2 --set optim.micro_batch=$mb
done

# 3. gradient_as_bucket_view: memory and time, against ddp2-mb4 and ddp2-mb32.
for mb in 4 32; do
    run "ddp2-mb$mb-bucketview" 2 --set optim.micro_batch=$mb --set runtime.gradient_as_bucket_view=true
done

# 4. Gradient accumulation with no_sync: one all-reduce per K micro-batches. SE(K) = ddp2-accumK / ddp1-accumK.
for k in 2 4; do
    run "ddp1-mb8-accum$k" 1 --set optim.grad_accum=$k
    run "ddp2-mb8-accum$k" 2 --set optim.grad_accum=$k
done

cat "$OUT/runs.csv"
