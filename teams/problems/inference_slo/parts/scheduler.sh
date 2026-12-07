#!/bin/bash
# Part "scheduler": FIFO by arrival (ties by id), no overtaking; a put-back request keeps its place.
set -e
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
