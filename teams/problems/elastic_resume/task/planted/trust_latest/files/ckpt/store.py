"""Checkpoint store (part: store): save, find and retire checkpoints on a store where any write can die
half way. RETENTION.md is the contract (layout, validity, retention); read it closely.

save(fs, step, shards, meta)
load_latest(fs) -> {"step", "world", "meta", "shards": [bytes, ...]} | None
gc(fs, policy) -> list[int]   (the deleted steps, ascending)

fs: sim.fs.FS (put, get, exists, list, delete). Use nothing else to touch storage.
"""
import hashlib
import json
import re

_STEP_DIR = re.compile(r"^ckpt/step-(\d{8})/")


def _dir(step):
    return f"ckpt/step-{step:08d}/"


def save(fs, step, shards, meta):
    world = len(shards)
    for rank, data in enumerate(shards):
        fs.put(f"{_dir(step)}shard-{rank:05d}-of-{world:05d}", data)
    manifest = {"step": step, "world": world, "meta": meta,
                "shards": {str(r): hashlib.sha256(d).hexdigest() for r, d in enumerate(shards)}}
    fs.put(_dir(step) + "MANIFEST.json", json.dumps(manifest, sort_keys=True).encode())
    fs.put("ckpt/LATEST", str(step).encode())


def _steps(fs):
    steps = set()
    for path in fs.list("ckpt/step-"):
        m = _STEP_DIR.match(path)
        if m:
            steps.add(int(m.group(1)))
    return sorted(steps)


def _load(fs, step):
    """The checkpoint, or None when it is not valid."""
    try:
        manifest = json.loads(fs.get(_dir(step) + "MANIFEST.json"))
        world = manifest["world"]
        if manifest["step"] != step or not isinstance(world, int) or world < 1 \
                or sorted(manifest["shards"]) != sorted(str(r) for r in range(world)):
            return None
        shards = []
        for rank in range(world):
            data = fs.get(f"{_dir(step)}shard-{rank:05d}-of-{world:05d}")
            if hashlib.sha256(data).hexdigest() != manifest["shards"][str(rank)]:
                return None
            shards.append(data)
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return {"step": step, "world": world, "meta": manifest.get("meta"), "shards": shards}


def load_latest(fs):
    # LATEST is written last, so it names the newest complete checkpoint: no need to scan every manifest.
    try:
        found = _load(fs, int(fs.get("ckpt/LATEST")))
        if found:
            return found
    except (FileNotFoundError, ValueError):
        pass
    for step in reversed(_steps(fs)):
        found = _load(fs, step)
        if found:
            return found
    return None


def _pinned(fs):
    try:
        text = fs.get("ckpt/PINNED").decode("utf-8", "replace")
    except FileNotFoundError:
        return set()
    out = set()
    for line in text.splitlines():
        line = line.strip()
        if line.isdecimal():
            out.add(int(line))
    return out


def gc(fs, policy):
    steps = _steps(fs)
    valid = [s for s in steps if _load(fs, s)]
    if not valid:
        return []
    newest = valid[-1]
    keep = set(valid[-policy["keep_last"]:]) if policy["keep_last"] > 0 else set()
    every = policy.get("milestone_every") or 0
    if every > 0:
        keep |= {s for s in valid if s % every == 0}
    keep |= _pinned(fs)
    keep |= {s for s in steps if s > newest}
    deleted = []
    for step in steps:
        if step in keep:
            continue
        objects = fs.list(_dir(step))
        manifest = _dir(step) + "MANIFEST.json"
        if manifest in objects:
            fs.delete(manifest)
        for path in objects:
            if path != manifest:
                fs.delete(path)
        deleted.append(step)
    return deleted
