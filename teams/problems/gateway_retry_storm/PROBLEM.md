# Stop the retry storm (team task)

Read `/app/TEAM.md` and `/app/RETRY_POLICY.md`. An LLM inference gateway in `/app` routes requests from
several tenants to six model replicas that have bad minutes. It is wrong for four independent reasons,
one per module in `/app/gw`: prefix-affinity routing with bounded loads (`ring.py`), per-tenant rate
limits (`limiter.py`), the circuit breaker (`breaker.py`) and the retry policy, which must follow
`RETRY_POLICY.md` (`retry.py`). Each module's docstring is its contract; `sim/` and `checks.py` are shared
and are not where the bugs are.

Fix all four so that `python3 /app/check.py` passes. Hidden checks score each part on its own (0.2 each)
and then run the whole gateway through replica incidents on other seeds, where every request's outcome,
attempts and replicas must match the reference (0.2). Use only the standard library.
