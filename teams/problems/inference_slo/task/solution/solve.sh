#!/bin/bash
# Reference: every part fixed (the same scripts as parts/*.sh, in order).
set -e

# --- part: scheduler
cat > /app/serve/scheduler.py <<'PY'
"""Prefill scheduler (part: scheduler)."""
import bisect


class Scheduler:
    """Waiting requests in arrival order (ties by id); next_batch takes from the head while the
    prompts fit in the budget and stops at the first that does not (no overtaking, so no starvation)."""

    def __init__(self, max_batch_tokens):
        self.max_batch_tokens = max_batch_tokens
        self._waiting = []  # sorted [(arrival, id, req)]

    def add(self, req):
        bisect.insort(self._waiting, (req.arrival, req.id, req), key=lambda e: (e[0], e[1]))

    def next_batch(self, budget):
        budget = min(budget, self.max_batch_tokens)
        batch, used = [], 0
        while self._waiting and used + self._waiting[0][2].prompt <= budget:
            req = self._waiting.pop(0)[2]
            batch.append(req)
            used += req.prompt
        return batch

    def __len__(self):
        return len(self._waiting)
PY

# --- part: kv_cache
cat > /app/serve/kv_cache.py <<'PY'
"""KV-cache block allocator (part: kv_cache)."""


class OutOfBlocks(Exception):
    pass


class BlockAllocator:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = num_blocks
        self._held = {}  # req_id -> blocks

    def blocks_for(self, tokens):
        return -(-tokens // self.block_size)

    def allocate(self, req_id, tokens):
        need = self.blocks_for(tokens)
        if need > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= need
        self._held[req_id] = self._held.get(req_id, 0) + need

    def grow(self, req_id, tokens):
        extra = self.blocks_for(tokens) - self._held.get(req_id, 0)
        if extra <= 0:
            return
        if extra > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= extra
        self._held[req_id] = self._held.get(req_id, 0) + extra

    def release(self, req_id):
        self.free_blocks += self._held.pop(req_id, 0)
PY

# --- part: metrics
python3 - <<'PY'
p = "/app/serve/metrics.py"
s = open(p).read()
old = s[s.index("def fleet_p99"):]
s = s.replace(old, '''def fleet_p99(per_worker_counts):
    """The p99 latency of the whole fleet, from each worker's histogram."""
    merged = [sum(column) for column in zip(*per_worker_counts)] if per_worker_counts else []
    return percentile(merged, 0.99) if merged else None
''')
open(p, "w").write(s)
PY

# --- part: admission
python3 - <<'PY'
p = "/app/serve/admission.py"
s = open(p).read()
old = s[s.index("    def admit"):]
s = s.replace(old, '''    def admit(self, req, queue_len):
        if queue_len >= self.max_queue:
            return False
        if req.prompt > self.max_batch_tokens:
            return False
        return self.allocator.blocks_for(req.prompt + req.max_new) <= self.allocator.num_blocks
''')
open(p, "w").write(s)
PY
