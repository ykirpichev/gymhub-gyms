#### Approach

A direct translation. The `(step + 1)` in the warmup makes the first step non-zero (a zero learning rate wastes a step),
and the `max(1, …)` guards the division when there are no decay steps.

#### Why this shape

Warmup gives Adam's second-moment estimate time to settle before steps get large. Cosine decay spends most of the run
near the peak and anneals smoothly at the end, which in practice beats step decay. A floor (`min_lr`, often a tenth of
the peak) keeps late steps useful. Recent large runs also use **warmup-stable-decay**: flat at the peak, then a short
decay, which makes it cheap to continue training from a checkpoint taken before the decay.

**Interview focus:** off-by-one at the warmup boundary; the reason for warmup with Adam.

#### Worked solution

```python
import math


def solve(max_lr: float, min_lr: float, warmup: int, total: int) -> list[float]:
    out = []
    for step in range(total):
        if step < warmup:
            out.append(max_lr * (step + 1) / warmup)
        else:
            progress = (step - warmup) / max(1, total - warmup)
            out.append(min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress)))
    return out
```
