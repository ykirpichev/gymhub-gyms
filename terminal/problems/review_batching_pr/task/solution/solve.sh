#!/bin/bash
set -e
cat > /app/batcher/batching.py <<'PY'
"""Batch tokenized requests for the model server (length-sorted, greedily packed)."""


def run_batched(requests, model_fn, max_batch_size, max_batch_tokens, pad_id=0):
    for i, req in enumerate(requests):
        if len(req) > max_batch_tokens:
            raise ValueError(f"request {i} has {len(req)} tokens; the batch budget is {max_batch_tokens}")
    order = sorted(range(len(requests)), key=lambda i: len(requests[i]))
    batches, current, width = [], [], 0
    for i in order:
        new_width = max(width, len(requests[i]))
        if current and (len(current) + 1 > max_batch_size or (len(current) + 1) * new_width > max_batch_tokens):
            batches.append(current)
            current, new_width = [], len(requests[i])
        current.append(i)
        width = new_width
    if current:
        batches.append(current)

    results = [None] * len(requests)
    for batch in batches:
        width = max(len(requests[i]) for i in batch)
        rows = [list(requests[i]) + [pad_id] * (width - len(requests[i])) for i in batch]
        outputs = model_fn(rows)
        for i, out in zip(batch, outputs):
            results[i] = list(out[: len(requests[i])])
    return results
PY
