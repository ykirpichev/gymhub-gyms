"""Checkpoint store (part: store): save, find and retire checkpoints on a store where any write can die
half way. RETENTION.md is the contract (layout, validity, retention); read it closely.

save(fs, step, shards, meta)
load_latest(fs) -> {"step", "world", "meta", "shards": [bytes, ...]} | None
gc(fs, policy) -> list[int]   (the deleted steps, ascending)

fs: sim.fs.FS (put, get, exists, list, delete). Use nothing else to touch storage.
"""

import hashlib
import json


def _dir(step):
    return f"ckpt/step-{step:08d}/"


def save(fs, step, shards, meta):
    world = len(shards)
    manifest = {"step": step, "world": world, "meta": meta,
                "shards": {str(r): hashlib.sha256(d).hexdigest() for r, d in enumerate(shards)}}
    fs.put(_dir(step) + "MANIFEST.json", json.dumps(manifest, sort_keys=True).encode())
    fs.put("ckpt/LATEST", str(step).encode())
    for rank, data in enumerate(shards):
        fs.put(f"{_dir(step)}shard-{rank:05d}-of-{world:05d}", data)


def load_latest(fs):
    if not fs.exists("ckpt/LATEST"):
        return None
    step = int(fs.get("ckpt/LATEST"))
    manifest = json.loads(fs.get(_dir(step) + "MANIFEST.json"))
    world = manifest["world"]
    shards = [fs.get(f"{_dir(step)}shard-{r:05d}-of-{world:05d}") for r in range(world)]
    return {"step": step, "world": world, "meta": manifest["meta"], "shards": shards}


def gc(fs, policy):
    steps = sorted({int(p.split("/")[1][5:]) for p in fs.list("ckpt/step-")})
    doomed = steps[:-policy["keep_last"]] if policy["keep_last"] else steps
    for step in doomed:
        for path in fs.list(_dir(step)):
            fs.delete(path)
    return doomed
