# Warmup and cosine decay

Return the learning rate at each of the steps `0 .. total - 1` for linear warmup followed by cosine decay:

- for `step < warmup`: `lr = max_lr * (step + 1) / warmup`;
- otherwise, with `progress = (step - warmup) / max(1, total - warmup)`:
  `lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))`.

Return a list of `total` floats. `0 ≤ warmup ≤ total`.
