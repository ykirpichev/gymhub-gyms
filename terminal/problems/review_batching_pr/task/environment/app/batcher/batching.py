"""Batch tokenized requests for the model server.

PR #412 (by a teammate): "Sort requests by length before batching so batches carry less padding.
Cuts padded tokens by ~40% on our traffic. Tests pass."
"""


def run_batched(requests, model_fn, max_batch_size, max_batch_tokens, pad_id=0):
    """Run `model_fn` over `requests` (lists of token ids) in padded batches and return one output
    per request. See README.md for the contract."""
    order = sorted(range(len(requests)), key=lambda i: len(requests[i]))
    batches, current = [], []
    for i in order:
        if len(requests[i]) > max_batch_tokens:
            raise ValueError(f"request {i} has {len(requests[i])} tokens; the batch budget is {max_batch_tokens}")
        if len(current) == max_batch_size or sum(len(requests[j]) for j in current) + len(requests[i]) > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(i)
        if len(current) == max_batch_size:
            batches.append(current)
            current = []

    results = []
    for batch in batches:
        width = max(len(requests[i]) for i in batch)
        rows = [requests[i] + [pad_id] * (width - len(requests[i])) for i in batch]
        outputs = model_fn(rows)
        for i, out in zip(batch, outputs):
            results.append(out[: len(requests[i])])
    return results
