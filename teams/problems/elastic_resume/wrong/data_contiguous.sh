#!/bin/bash
# Wrong: every part right except data, which gives each rank a contiguous run of the batch.
set -e
cat > /app/ckpt/shard.py <<'PY'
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
    size = -(-size // align) * align
    start = min(rank * size, total)
    return [start, min(start + size, total)]


def reshard_plan(total, old_world, new_world, align):
    old = [shard_range(total, old_world, r, align) for r in range(old_world)]
    plan = []
    for rank in range(new_world):
        start, end = shard_range(total, new_world, rank, align)
        reads = []
        for old_rank, (o_start, o_end) in enumerate(old):
            lo, hi = max(start, o_start), min(end, o_end)
            if lo < hi:
                reads.append([old_rank, lo - o_start, hi - lo])
        plan.append(reads)
    return plan


def decay_mask(layout, start, end):
    out, pos = [], 0
    for name, numel in layout:
        decays = not (name.endswith(".bias") or "norm" in name)
        for i in range(pos, pos + numel):
            if start <= i < end:
                out.append(decays)
        pos += numel
    return out
PY
cat > /app/ckpt/optim.py <<'PY'
"""Optimizer (part: optim): the learning-rate schedule, gradient clipping and the update, in fixed point
(1.0 = 65536 for weights and gradients; learning rates are integers over cfg["lr_den"]). Use integer
arithmetic exactly as written: // is floor division, as Python's.

lr_at(step, cfg) -> int
    `step` is how many updates were already made (0 for the first). cfg: {"peak", "min", "warmup", "total_steps"}.
    Warm-up: for step < warmup, peak * (step + 1) // warmup. After it, linear decay:
    max(min, peak - (peak - min) * (step - warmup) // max(1, total_steps - warmup)); from total_steps on, min.
clip_scale(norm_sq, max_norm_sq) -> int
    The factor (65536 = 1.0) that brings the gradient's squared norm down to at most max_norm_sq:
    65536 when norm_sq <= max_norm_sq, else isqrt(max_norm_sq * 65536 * 65536 // norm_sq).
step(params, moms, grads, mask, lr, cfg) -> (new_params, new_moms)
    Momentum SGD with decoupled weight decay, element by element; cfg: {"beta": [num, den], "wd": [num, den], "lr_den"}:
        m = moms[i] * beta_num // beta_den + grads[i]
        p = params[i] - lr * m // lr_den - (params[i] * wd_num // wd_den if mask[i] else 0)
    Returns new lists; the arguments are not changed.
"""
from math import isqrt


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["peak"] * (step + 1) // cfg["warmup"]
    if step >= cfg["total_steps"]:
        return cfg["min"]
    span = max(1, cfg["total_steps"] - cfg["warmup"])
    return max(cfg["min"], cfg["peak"] - (cfg["peak"] - cfg["min"]) * (step - cfg["warmup"]) // span)


def clip_scale(norm_sq, max_norm_sq):
    if norm_sq <= max_norm_sq:
        return 65536
    return isqrt(max_norm_sq * 65536 * 65536 // norm_sq)


def step(params, moms, grads, mask, lr, cfg):
    bn, bd = cfg["beta"]
    wn, wd = cfg["wd"]
    new_p, new_m = [], []
    for p, m0, g, decays in zip(params, moms, grads, mask):
        m = m0 * bn // bd + g
        new_m.append(m)
        new_p.append(p - lr * m // cfg["lr_den"] - (p * wn // wd if decays else 0))
    return new_p, new_m
PY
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
        first = step * g + (rank * rounds + a) * micro
        out.append([stream(p, n, seed) for p in range(first, first + micro)])
    return out
PY
cat > /app/ckpt/store.py <<'PY'
"""Checkpoint store (part: store): save, find and retire checkpoints on a store where any write can die
half way. RETENTION.md is the contract (layout, validity, retention); read it closely.

save(fs, step, shards, meta)
load_latest(fs) -> {"step", "world", "meta", "shards": [bytes, ...]} | None
gc(fs, policy) -> list[int]   (the deleted steps, ascending)

fs: sim.fs.FS (put, get, exists, list, delete). Use nothing else to touch storage.
"""
import hashlib
import json
import re

_STEP_DIR = re.compile(r"^ckpt/step-(\d{8})/")


def _dir(step):
    return f"ckpt/step-{step:08d}/"


def save(fs, step, shards, meta):
    world = len(shards)
    for rank, data in enumerate(shards):
        fs.put(f"{_dir(step)}shard-{rank:05d}-of-{world:05d}", data)
    manifest = {"step": step, "world": world, "meta": meta,
                "shards": {str(r): hashlib.sha256(d).hexdigest() for r, d in enumerate(shards)}}
    fs.put(_dir(step) + "MANIFEST.json", json.dumps(manifest, sort_keys=True).encode())
    fs.put("ckpt/LATEST", str(step).encode())


def _steps(fs):
    steps = set()
    for path in fs.list("ckpt/step-"):
        m = _STEP_DIR.match(path)
        if m:
            steps.add(int(m.group(1)))
    return sorted(steps)


def _load(fs, step):
    """The checkpoint, or None when it is not valid."""
    try:
        manifest = json.loads(fs.get(_dir(step) + "MANIFEST.json"))
        world = manifest["world"]
        if manifest["step"] != step or not isinstance(world, int) or world < 1 \
                or sorted(manifest["shards"]) != sorted(str(r) for r in range(world)):
            return None
        shards = []
        for rank in range(world):
            data = fs.get(f"{_dir(step)}shard-{rank:05d}-of-{world:05d}")
            if hashlib.sha256(data).hexdigest() != manifest["shards"][str(rank)]:
                return None
            shards.append(data)
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return {"step": step, "world": world, "meta": manifest.get("meta"), "shards": shards}


def load_latest(fs):
    for step in reversed(_steps(fs)):
        found = _load(fs, step)
        if found:
            return found
    return None


def _pinned(fs):
    try:
        text = fs.get("ckpt/PINNED").decode("utf-8", "replace")
    except FileNotFoundError:
        return set()
    out = set()
    for line in text.splitlines():
        line = line.strip()
        if line.isdecimal():
            out.add(int(line))
    return out


def gc(fs, policy):
    steps = _steps(fs)
    valid = [s for s in steps if _load(fs, s)]
    if not valid:
        return []
    newest = valid[-1]
    keep = set(valid[-policy["keep_last"]:]) if policy["keep_last"] > 0 else set()
    every = policy.get("milestone_every") or 0
    if every > 0:
        keep |= {s for s in valid if s % every == 0}
    keep |= _pinned(fs)
    keep |= {s for s in steps if s > newest}
    deleted = []
    for step in steps:
        if step in keep:
            continue
        objects = fs.list(_dir(step))
        manifest = _dir(step) + "MANIFEST.json"
        if manifest in objects:
            fs.delete(manifest)
        for path in objects:
            if path != manifest:
                fs.delete(path)
        deleted.append(step)
    return deleted
PY
