"""Sharding (part: shard): how the flat parameter buffer is split across ranks, and how to move it to a
different number of ranks.

The model's parameters are one flat buffer of `total` elements, laid out in the order of `layout`, a list
of [name, numel].

shard_range(total, world, rank, align) -> [start, end]
    Every rank gets a slice of the same nominal size: size = ceil(total / world), rounded up to a multiple
    of `align` (align >= 1). Rank r covers [r * size, (r + 1) * size), clipped to [0, total]; so the last
    ranks may get a short slice or an empty one (start == end == total).
reshard_plan(total, old_world, new_world, align) -> list (one per new rank) of reads [old_rank, offset, length]
    How each new rank builds its slice from the old ranks' slices: the reads, in order of position in the
    flat buffer, each one a contiguous run inside one old rank's slice (offset is relative to that old
    rank's start). No zero-length reads; a new rank with an empty slice gets [].
decay_mask(layout, start, end) -> list[bool]
    For each element of the flat range [start, end): False when it belongs to a parameter whose name ends
    in ".bias" or whose name contains "norm" (those are not weight-decayed), else True.
"""


def shard_range(total, world, rank, align):
    size = -(-total // world)
    return [rank * size, min((rank + 1) * size, total)]


def reshard_plan(total, old_world, new_world, align):
    old_size = -(-total // old_world)
    plan = []
    for rank in range(new_world):
        start, end = shard_range(total, new_world, rank, align)
        reads = []
        pos = start
        while pos < end:
            old_rank = pos // old_size
            take = min(end, (old_rank + 1) * old_size) - pos
            reads.append([old_rank, pos - old_rank * old_size, take])
            pos += take
        plan.append(reads)
    return plan


def decay_mask(layout, start, end):
    flags = []
    for name, numel in layout:
        flags += [("bias" not in name)] * numel
    return flags[start:end]
