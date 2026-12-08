# multi-gpu-llm-lab

A study of distributed LLM training: how much of a single GPU's efficiency survives when the
training is spread across several GPUs. Measured on one node with 2 GPUs (budget constraint).

## Phase 1: optimize one GPU

Maximize tokens/s on a single GPU, one lever at a time, without changing what is computed
(see the correctness guard below):

- dataloader workers, pinned memory, non-blocking copies
- tf32, then bf16 autocast
- flash attention (SDPA) vs eager attention
- `torch.compile`
- fused AdamW

## Phase 2: keep that performance on 2 GPUs with DDP

Freeze the Phase 1 config and measure the scaling efficiency `SE = MFU(2) / MFU(1)`:

- micro-batch sweep, comparing bare, DDP with 1 GPU and DDP with 2 GPUs
- `gradient_as_bucket_view` to cut DDP's memory overhead
- gradient accumulation with `no_sync()`

## MFU convention

```
MFU = tokens_per_second × flops_per_token / (peak_flops × world_size)
flops_per_token = 6 × N_params + 12 × n_layer × n_head × head_dim × block_size
```

- `6 × N_params`: 2 FLOPs per multiply-add, times 3 for forward plus backward.
- The second term is attention, which has no parameters.
- These are model FLOPs: recomputation (flash attention backward, activation checkpointing) is not counted.

The denominator is the **bf16 dense peak** of the device for every run, fp32 and tf32 included.
A fixed ceiling keeps runs at different precisions comparable: switching fp32 → bf16 must raise MFU,
not lower it because the denominator moved. Change `metrics.peak_flops` only when the hardware changes.

## Correctness guard

A lever passes when its training loss stays within **0.02** of the reference run over the first
**50 steps**, same seed and same batches:

```
uv run mgll compare out/metrics/<reference-run> out/metrics/<candidate-run>... --steps 50
```

The final validation loss is not the guard. With a constant learning rate and no warmup, runs that
compute the same thing leave the early loss plateau (~6.4) at different steps, so after ~60 steps their
curves split chaotically. In Phase 1 two bf16 runs ended 0.3 apart while agreeing within 0.01 over
their first 50 steps.
