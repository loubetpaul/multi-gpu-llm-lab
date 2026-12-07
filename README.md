# multi-gpu-llm-lab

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
