#!/bin/bash
# Wrong: kv_cache, metrics and admission fixed; the scheduler keeps arrival order but still lets a small
# request overtake one that does not fit, so in a flood long documents starve. Scores 0.6 at most.
set -e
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
cat > /app/serve/scheduler.py <<'PY'
"""Prefill scheduler (part: scheduler)."""


class Scheduler:
    def __init__(self, max_batch_tokens):
        self.max_batch_tokens = max_batch_tokens
        self._waiting = []

    def add(self, req):
        self._waiting.append(req)
        self._waiting.sort(key=lambda r: (r.arrival, r.id))

    def next_batch(self, budget):
        budget = min(budget, self.max_batch_tokens)
        batch, used, keep = [], 0, []
        for req in self._waiting:
            if used + req.prompt <= budget:
                batch.append(req)
                used += req.prompt
            else:
                keep.append(req)
        self._waiting = keep
        return batch

    def __len__(self):
        return len(self._waiting)
PY
