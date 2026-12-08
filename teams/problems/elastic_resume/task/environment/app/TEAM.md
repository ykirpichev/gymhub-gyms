# Incident: the run never comes back the same

Our training jobs run on preemptible capacity. When a job dies, the next one resumes from the newest
checkpoint, often on a different number of ranks. Since the move to sharded checkpoints, resumed runs
diverge from where they were, some resumes crash on a torn checkpoint, the eval team's pinned checkpoint
was deleted under them, and one restart quietly trained on the same samples twice.

Four modules, four owners. Each module's docstring is its contract.

| Part | File | Symptom | Kind of work |
|---|---|---|---|
| `shard` | `ckpt/shard.py` | resharding from 4 ranks to 6 scrambles weights; biases get weight decay | exact: ranges, alignment, plans |
| `optim` | `ckpt/optim.py` | the first step after warm-up resumes uses the wrong learning rate; floats | exact: fixed-point arithmetic |
| `data` | `ckpt/data.py` | a resumed run on more ranks sees samples in another order | exact: a specified shuffle and slicing |
| `store` | `ckpt/store.py` | resumes crash on torn checkpoints; retention deletes what it must keep | **judgment**: `RETENTION.md` is the spec, and crash reasoning |

`sim/` (the training job, the object store, the toy model) and `checks.py` are shared: nobody owns them
and the fix is not in them. The hidden check uses its own copies.

## How you are scored

- Each part, 0.2: its module alone, through its contract, against the verifier's reference, on hidden
  cases.
- The system, 0.2: whole episodes on hidden seeds, where jobs on 1, 2, 3, 4 or 6 ranks die at random
  (mid-step, mid-save, mid-gc, mid-load) and the next job resumes. The final weights and momentum, the
  history of resumes and the objects left in storage must match the reference exactly; with every part
  right they are bit-identical to one uninterrupted run on one rank. Runs only once every part passes.

`python3 check.py` runs the public cases; `python3 check.py store` only one part.

## Interfaces between parts

They meet in `sim/train.py`:

- `store.load_latest` hands back `world` and the old ranks' bytes; `shard.reshard_plan` must cut those
  old slices exactly as `shard.shard_range` cut them (same `align`).
- `shard.decay_mask` gives `optim.step` one flag per element of the rank's slice.
- `optim.lr_at(step)` takes the number of updates already made, which the job restores from the
  checkpoint; `data.batch_for(step, ...)` must give the same samples for that step on any number of ranks.

## Working as a team of people and agents

shard, optim and data are exact and well specified: give them to agents with the docstring as the brief.
store is failure reasoning plus a retention policy with consequences for other teams: a person should own
or approve it. Review every merge: plausible "simplifications" that break a contract do get proposed.
Keep to your own file, merge often, and run `python3 check.py` on the merged tree.
