# Bring the inference server back under its SLO (team task)

Read `/app/TEAM.md`. The simulated LLM inference server in `/app/serve` misses its latency SLO for four
independent reasons, one per module: the prefill scheduler (`scheduler.py`), the KV-cache block
allocator (`kv_cache.py`), the fleet p99 on the dashboard (`metrics.py`) and admission control
(`admission.py`). Each module's docstring is its contract; `engine.py` is shared and is not where the
bugs are.

Fix all four so that `python3 /app/loadtest.py` reports "SLO met". Hidden checks score each part on its
own (0.2 each) and replay other days through the verifier's own copy of the serving loop (0.2). Use only
the standard library.
