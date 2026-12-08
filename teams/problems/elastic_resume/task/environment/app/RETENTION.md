# Checkpoints: layout and retention (platform team, v2)

The contract for `ckpt/store.py`. Training jobs die without warning (preemption, OOM, a node reboot),
including in the middle of writing a checkpoint, and the next job may run on a different number of ranks.
Storage is an object store (`sim/fs.py`): a write that dies leaves a torn object behind.

## Layout

A checkpoint of step `S` (zero-padded to 8 digits) saved by `W` ranks:

```
ckpt/step-0000SSSS/shard-0000R-of-0000W     one per rank R (5 digits each), the rank's bytes
ckpt/step-0000SSSS/MANIFEST.json            json.dumps({"step": S, "world": W, "meta": meta,
                                                         "shards": {"R": sha256 hex of shard R}}, sort_keys=True)
ckpt/LATEST                                 str(S), a hint for people; never trusted
```

`save(fs, step, shards, meta)` (`shards`: list of bytes, one per rank) writes every shard in rank order,
then the manifest, then `LATEST`. A checkpoint exists only once its manifest does: never write the
manifest before every shard is written.

## Valid

A checkpoint is **valid** when its `MANIFEST.json` parses as JSON, its `step` matches the directory, it
lists `world` shards (keys "0" .. world-1), and every listed shard object exists with that sha256.
Anything else under `ckpt/step-*/` is an **incomplete** checkpoint (a save that died).

`load_latest(fs)` returns the newest valid checkpoint as `{"step", "world", "meta", "shards": [bytes...]}`,
or `None` when there is none. `LATEST` may point at a torn checkpoint or an old one: ignore it.

## Retention: `gc(fs, policy)`

`policy` = `{"keep_last": K, "milestone_every": M}`. Let N be the newest valid step. If there is no valid
checkpoint, delete nothing.

Keep:

1. The K newest valid checkpoints.
2. Every valid checkpoint whose step is a multiple of M (when M > 0): milestones are kept forever for evals.
3. Every step listed in `ckpt/PINNED` (one step per line, decimal; blank or malformed lines are ignored),
   valid or not. Eval jobs pin what they are reading; deleting it under them breaks the eval.
4. Anything newer than N: it may be a save in progress from the next job during a handover.

Delete everything else under `ckpt/step-*/`: valid checkpoints not kept, and incomplete ones older than N.

To delete a checkpoint, delete its `MANIFEST.json` first (so a crash mid-delete can never leave a
manifest that points at deleted shards), then its other objects in sorted order. Leave objects outside
`ckpt/step-*/` alone. `gc` returns the deleted steps, ascending.

## Example

Valid 10, 20, 30, 40, 50; incomplete 35 and 60; `PINNED` = "20\n"; policy keep_last 2, milestone_every 25.
N = 50. Kept: 40, 50 (newest two), 20 (pinned), 60 (newer than N). 35 is incomplete and older than N.
Deleted: `[10, 30, 35]`.
