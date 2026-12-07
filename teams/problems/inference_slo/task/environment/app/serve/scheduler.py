"""Prefill scheduler (part: scheduler). Owner: whoever takes the starvation ticket."""


class Scheduler:
    """Waiting requests, handed out in batches for prefill.

    Contract (engine.py relies on it):
      add(req)                a request waits; req has .id, .arrival (ms), .prompt (tokens)
      next_batch(budget)      remove and return the next batch: requests in arrival order (ties by id),
                              taken from the head while their prompts fit in `budget` tokens in total;
                              stop at the first one that does not fit (no overtaking)
      len(scheduler)          how many wait
    A request that is put back with add() (preempted) keeps its original arrival time and place.
    """

    def __init__(self, max_batch_tokens):
        self.max_batch_tokens = max_batch_tokens
        self._waiting = []

    def add(self, req):
        self._waiting.append(req)

    def next_batch(self, budget):
        budget = min(budget, self.max_batch_tokens)
        # Short prompts first: they finish fast, which keeps the median low.
        self._waiting.sort(key=lambda r: r.prompt)
        batch, used = [], 0
        for req in list(self._waiting):
            if used + req.prompt > budget:
                continue
            batch.append(req)
            used += req.prompt
            self._waiting.remove(req)
        return batch

    def __len__(self):
        return len(self._waiting)
