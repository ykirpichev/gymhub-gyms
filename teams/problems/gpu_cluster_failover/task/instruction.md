# Never give one GPU to two jobs (team task)

Read `/app/TEAM.md` and `/app/PLACEMENT.md`. A GPU cluster's scheduler in `/app` runs as two replicas
that take turns leading through a lease; the leader places multi-GPU jobs, preempts borrowed GPUs for teams
under their guarantee, and sends bind/unbind commands to each machine's agent over a network that can hold
messages back. It is wrong for four independent reasons, one per module in `/app/gpusched`: the leader lease
(`lease.py`), the machine agent (`node.py`), gang placement, which must follow `PLACEMENT.md`
(`placement.py`), and quota preemption (`quota.py`). Each module's docstring is its contract; `sim/` and
`checks.py` are shared and are not where the bugs are.

Fix all four so that `python3 /app/check.py` passes. Hidden checks score each part on its own (0.2 each)
and then run whole clusters with failovers and stalled leaders on other seeds: every job must finish, the
run must match the reference, and no machine may hold GPUs for a job that is not running there (0.2). Use
only the standard library.
