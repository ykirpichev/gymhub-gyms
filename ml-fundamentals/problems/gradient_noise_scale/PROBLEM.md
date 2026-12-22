# Estimate the useful batch size

Before renting more GPUs, estimate whether a larger batch would help. A data-parallel job already gives you what you need: each worker's gradient before averaging.

`grads` holds `M ≥ 2` worker gradients with `P` entries each. Each one is the mean over `per_worker` independent examples.

1. `trace`: estimate the total variance of a **single** example's gradient, `tr(Σ)`. Sum over the coordinates the sample variance across workers (`ddof=1`), then scale from a mean of `per_worker` examples to one example.
2. `signal`: estimate `‖G‖²`. The squared length of the average gradient is too large on average, by exactly the variance of that average, `trace / (M · per_worker)`. Subtract it.
3. `scale = trace / signal`, or `None` if `signal ≤ 0` (the noise hides the gradient; measure more).

Return `[trace, signal, scale]`.
