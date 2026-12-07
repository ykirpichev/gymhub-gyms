# Incident 2291: adapter server OOM at startup

When the adapter server starts, its 32 request threads all ask `LoadingCache.get()` for the same few
LoRA adapters at once. Each adapter was loaded up to 32 times in parallel, and the host ran out of
memory. `test_cache.py` passes.

A first fix wrapped `get()` in one global lock. Memory was fine, but a cold start took 9x longer and
requests for adapters that were already loaded queued behind unrelated loads, so it was reverted.
