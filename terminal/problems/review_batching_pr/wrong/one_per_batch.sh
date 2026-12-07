#!/bin/bash
# Wrong: "safe" fix that sends every request alone; correct results, far too many model calls.
cat > /app/batcher/batching.py <<'PY'
def run_batched(requests, model_fn, max_batch_size, max_batch_tokens, pad_id=0):
    for i, req in enumerate(requests):
        if len(req) > max_batch_tokens:
            raise ValueError("too long")
    return [list(model_fn([list(r)])[0][: len(r)]) for r in requests]
PY
