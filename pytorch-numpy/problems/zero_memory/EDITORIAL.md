#### A solution
```python
def solve(params_billion: float, world_size: int, gpu_gb: float) -> list[int | list[float]]:
    p = float(params_billion)
    n = world_size
    per_stage = [16 * p, 4 * p + 12 * p / n, 2 * p + 14 * p / n, 16 * p / n]
    first_fit = next((stage for stage, gb in enumerate(per_stage) if gb <= gpu_gb), -1)
    return [per_stage, first_fit]
```

#### Reading the numbers
For 7B on 8 GPUs, plain DDP needs 112 GB per GPU and cannot run on 80 GB cards. Sharding just the optimizer
state (stage 1) brings it to 38.5 GB. Stage 3 reaches 14 GB but adds parameter all-gathers to every forward and
backward. The 70B case shows why large models need many machines, or tensor and pipeline parallelism on top:
even fully sharded over 8 GPUs, 140 GB of state per GPU does not fit.

#### Pitfalls
- Using 2 bytes per parameter for "the model": that is only the weights.
- Forgetting that `N = 1` makes every stage the same.
