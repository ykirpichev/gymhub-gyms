#!/bin/bash
# Part "data": the specified LCG Fisher-Yates per epoch, round-major slicing, ValueError on uneven batches.
set -e
cat > /app/ckpt/data.py <<'PY'
"""Data order (part: data): which samples each rank trains on at each step, the same whatever the number
of ranks and however often the run restarts.

epoch_order(n, seed, epoch) -> list[int]
    A permutation of range(n): start from [0, 1, ..., n-1] and the state s = seed * 1000003 + epoch; for
    i = n-1 down to 1: s = (s * 6364136223846793005 + 1442695040888963407) mod 2**64, j = (s >> 33) % (i + 1),
    swap items i and j.
stream(position, n, seed) -> int
    The sample at `position` of the endless stream that concatenates epoch 0's order, epoch 1's, ...
batch_for(step, rank, world, cfg) -> list of micro-batches (lists of sample indices)
    cfg: {"n_samples", "seed", "global_batch", "micro_batch"}. Step `step` (0-based) consumes stream
    positions [step * G, (step + 1) * G) with G = global_batch. There are A = G // (world * micro_batch)
    accumulation rounds; ValueError when G is not a multiple of world * micro_batch. In round a, rank r takes
    positions step * G + (a * world + r) * micro_batch onwards, micro_batch of them.
"""

_MASK = (1 << 64) - 1


def epoch_order(n, seed, epoch):
    order = list(range(n))
    s = (seed * 1000003 + epoch) & _MASK
    for i in range(n - 1, 0, -1):
        s = (s * 6364136223846793005 + 1442695040888963407) & _MASK
        j = (s >> 33) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def stream(position, n, seed):
    return epoch_order(n, seed, position // n)[position % n]


def batch_for(step, rank, world, cfg):
    g, micro, n, seed = cfg["global_batch"], cfg["micro_batch"], cfg["n_samples"], cfg["seed"]
    if g % (world * micro):
        raise ValueError(f"global batch {g} is not a multiple of {world} ranks x {micro}")
    rounds = g // (world * micro)
    out = []
    for a in range(rounds):
        first = step * g + (a * world + rank) * micro
        out.append([stream(p, n, seed) for p in range(first, first + micro)])
    return out
PY
