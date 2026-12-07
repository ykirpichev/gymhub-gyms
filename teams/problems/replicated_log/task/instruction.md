# Stop the replicated store from losing writes (team task)

Read `/app/TEAM.md`. The simulated five-node, Raft-style key-value store in `/app/kv` breaks its promises
for four independent reasons, one per module: write-ahead log recovery (`wal.py`), answering vote
requests (`election.py`), the leader's commit index (`commit.py`) and exactly-once client sessions
(`sessions.py`). Each module's docstring is its contract; `cluster.py` is shared and is not where the
bugs are.

Fix all four so that `python3 /app/chaos.py` reports "all promises kept". Hidden checks score each part on
its own (0.2 each) and run other storms through the verifier's own copy of the cluster (0.2). Use only
the standard library.
