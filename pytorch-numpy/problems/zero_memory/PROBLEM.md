# ZeRO: what fits where

Mixed-precision training with Adam keeps 16 bytes of model state per parameter: 2 (16-bit weights) + 2 (16-bit gradients) + 12 (FP32 master weights, Adam's `m` and `v`). For `Ψ` parameters on `N` GPUs:

| stage | bytes per GPU |
|---|---|
| 0 | $16\Psi$ |
| 1 | $4\Psi + 12\Psi / N$ |
| 2 | $2\Psi + 14\Psi / N$ |
| 3 | $16\Psi / N$ |

Write `solve(params_billion, world_size, gpu_gb)` that returns `[per_stage, first_fit]`: `per_stage` is the list of the four stages' model-state memory per GPU in GB (with 1 GB = $10^9$ bytes, so `Ψ` billion parameters at `b` bytes each take `Ψ × b` GB), and `first_fit` is the lowest stage whose memory is at most `gpu_gb`, or `-1` if none fits. Activations are ignored.

```
solve(7, 8, 80)  ->  [[112.0, 38.5, 26.25, 14.0], 1]
```

#### What interviewers look for

- The 16 bytes per parameter, item by item, and why the optimizer state dominates.
- That stages 1 and 2 shrink only the sharded parts, so they approach $4\Psi$ and $2\Psi$, never zero.
- That model state is only part of the picture: activations, temporary buffers and fragmentation come on top.

#### Follow-ups

- What does stage 3 cost in communication, and when is that worth paying?
- How do 8-bit optimizers or CPU offload change the table?
- How much memory do activations take for a 7B model at sequence length 4096, and what reduces it?
