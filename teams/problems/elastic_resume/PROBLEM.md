# Resume the run on a different cluster (team task)

Read `/app/TEAM.md` and `/app/RETENTION.md`. A data-parallel training job in `/app` (a toy model in
fixed point, real mechanics) checkpoints its sharded state to an object store, dies at random, and resumes
on a different number of ranks. It is wrong for four independent reasons, one per module in `/app/ckpt`:
sharding and resharding (`shard.py`), the learning-rate schedule and update (`optim.py`), the data order
(`data.py`) and the checkpoint store with its retention policy (`store.py`, see `RETENTION.md`). Each
module's docstring is its contract; `sim/` and `checks.py` are shared and are not where the bugs are.

Fix all four so that `python3 /app/check.py` passes. Hidden checks score each part on its own (0.2 each)
and then replay whole episodes where jobs die mid-step, mid-save, mid-gc and mid-load and resume on 1 to 6
ranks: the final weights must be bit-identical to the reference and storage must hold the same objects
(0.2). Use only the standard library.
