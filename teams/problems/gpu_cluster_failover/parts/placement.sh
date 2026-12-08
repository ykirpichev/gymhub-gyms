#!/bin/bash
# Part "placement": PLACEMENT.md: aligned blocks, best fit, keep buddies whole, whole machines in one rack, ValueError on odd sizes.
set -e
cat > /app/gpusched/placement.py <<'PY'
"""Gang placement (part: placement): where a job's GPUs go. PLACEMENT.md is the contract.

place(n, nodes, rack_of) -> {node: [gpu ids]} | None
    n: GPUs the job needs; nodes: {node: [free GPU ids]} (8 GPUs per node, ids 0-7); rack_of: {node: rack}.
    None when the job cannot be placed now. ValueError for a size PLACEMENT.md does not allow.
    A pure function: it does not change its arguments.
"""


def _single(n, nodes):
    best = None
    for node in sorted(nodes):
        free = set(nodes[node])
        blocks = [list(range(s, s + n)) for s in range(0, 8, n) if all(g in free for g in range(s, s + n))]
        if blocks and (best is None or (len(free), node) < best[0]):
            best = ((len(free), node), node, blocks, free)
    if best is None:
        return None
    _key, node, blocks, free = best

    def buddy_free(block):
        if n == 8:
            return 0
        parent = 2 * n
        start = block[0] // parent * parent
        return sum(1 for g in range(start, start + parent) if g in free)

    return {node: min(blocks, key=lambda b: (buddy_free(b), b[0]))}


def place(n, nodes, rack_of):
    if n in (1, 2, 4, 8):
        return _single(n, nodes)
    if not isinstance(n, int) or n <= 8 or n % 8:
        raise ValueError(f"cannot place a job of {n} GPUs")
    whole = {}
    for node in sorted(nodes):
        if set(nodes[node]) >= set(range(8)):
            whole.setdefault(rack_of[node], []).append(node)
    fits = [(len(members), rack) for rack, members in whole.items() if len(members) >= n // 8]
    if not fits:
        return None
    _count, rack = min(fits)
    return {node: list(range(8)) for node in whole[rack][:n // 8]}
PY
