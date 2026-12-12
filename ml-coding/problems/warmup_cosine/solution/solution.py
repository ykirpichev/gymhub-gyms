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
