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
