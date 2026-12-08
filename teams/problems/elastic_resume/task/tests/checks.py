"""Every check of this task, as scenarios: scenario_<name>(mods, *args) -> observations (JSON).

The hidden check runs each scenario twice, against your code and against its reference, and compares the
observations; cases.json (hidden) picks the arguments, and examples.json holds public ones with their
expected results (python3 check.py runs them). A part's scenarios touch only that part's module, so each
part is scored on its own. The system scenario runs whole training jobs that die and resume on other
numbers of ranks, with all four parts.
"""
import copy
import hashlib
import importlib
import json
import random

from sim import fs as simfs, model, train  # noqa: F401  (imported before /app is on the path)

PACKAGE = "ckpt"
PART_WEIGHTS = {"shard": 0.2, "optim": 0.2, "data": 0.2, "store": 0.2}
SYSTEM_WEIGHT = 0.2


class Loader:
    def __call__(self, name):
        return importlib.import_module(f"{PACKAGE}.{name}")


def _call(fn, *args, raw=False):
    try:
        got = fn(*args)
        return got if raw else json.loads(json.dumps(got))
    except simfs.Crash:
        raise
    except Exception as exc:  # noqa: BLE001  (which exception is part of the contract)
        return {"raised": type(exc).__name__}


# ---- shard ----------------------------------------------------------------------------------------------
NAMES = ["embed.weight", "ln_f.norm.weight", "attn.bias", "attn.weight", "mlp.biased_gate", "bias.weight",
         "layernorm.weight", "head.bias", "rmsnorm", "x.bias.y"]


def scenario_shard_cases(mods, seed, n):
    shard = mods("shard")
    r = random.Random(f"shard:{seed}")
    out = []
    for _ in range(n):
        total, world, align = r.choice([0, 1, 2, r.randrange(3, 200)]), r.randrange(1, 10), r.choice([1, 1, 2, 4, 8, 16])
        out.append(["ranges", total, world, align, [_call(shard.shard_range, total, world, k, align) for k in range(world)]])
        new = r.randrange(1, 10)
        out.append(["plan", total, world, new, align, _call(shard.reshard_plan, total, world, new, align)])
        layout = [[r.choice(NAMES), r.randrange(0, 9)] for _ in range(r.randrange(1, 7))]
        size = sum(n for _x, n in layout)
        a = r.randrange(0, size + 1)
        b = r.randrange(a, size + 1)
        out.append(["mask", _call(shard.decay_mask, copy.deepcopy(layout), a, b)])
    return out


# ---- optim ----------------------------------------------------------------------------------------------
def scenario_optim_cases(mods, seed, n):
    optim = mods("optim")
    r = random.Random(f"optim:{seed}")
    out = []
    for _ in range(n):
        warmup = r.randrange(1, 12)
        cfg = {"peak": r.randrange(1, 10 ** 6), "min": 0, "warmup": warmup, "total_steps": warmup + r.randrange(0, 30)}
        cfg["min"] = r.randrange(0, cfg["peak"] + 1)
        out.append(["lr", [_call(optim.lr_at, s, dict(cfg)) for s in range(0, cfg["total_steps"] + 3)]])
        norm, cap = r.choice([0, r.randrange(1, 10 ** 6), r.randrange(1, 1 << 80)]), r.choice([1, 2 ** 20, 2 ** 50, r.randrange(1, 1 << 60)])
        out.append(["clip", _call(optim.clip_scale, norm, cap)])
        size = r.randrange(0, 12)
        params = [r.randrange(-(1 << 20), 1 << 20) for _ in range(size)]
        moms = [r.randrange(-(1 << 22), 1 << 22) for _ in range(size)]
        grads = [r.randrange(-(1 << 22), 1 << 22) for _ in range(size)]
        mask = [r.random() < 0.6 for _ in range(size)]
        ocfg = {"beta": r.choice([[9, 10], [99, 100], [0, 1]]), "wd": r.choice([[1, 1000], [0, 1], [3, 100]]), "lr_den": 1000000}
        args = [params, moms, grads, mask, r.randrange(0, 50000), ocfg]
        before = json.dumps(args)
        got = _call(optim.step, *args)
        out.append(["step", got, json.dumps(args) == before])
    return out


# ---- data -----------------------------------------------------------------------------------------------
def scenario_data_cases(mods, seed, n):
    data = mods("data")
    r = random.Random(f"data:{seed}")
    out = []
    for _ in range(n):
        size, s, epoch = r.choice([0, 1, 2, r.randrange(3, 60)]), r.randrange(0, 1 << 40), r.randrange(0, 5)
        out.append(["order", _call(data.epoch_order, size, s, epoch)])
        if size:
            out.append(["stream", [_call(data.stream, p, size, s) for p in r.sample(range(4 * size), min(6, 4 * size))]])
        micro, world = r.randrange(1, 4), r.randrange(1, 7)
        g = micro * world * r.randrange(1, 4) if r.random() < 0.85 else r.randrange(1, 30)
        cfg = {"n_samples": r.randrange(1, 40), "seed": r.randrange(0, 1000), "global_batch": g, "micro_batch": micro}
        step = r.randrange(0, 50)
        out.append(["batch", [_call(data.batch_for, step, k, world, dict(cfg)) for k in range(world)]])
    return out


# ---- store ----------------------------------------------------------------------------------------------
def _digest(found):
    if not isinstance(found, dict):
        return found
    return {"step": found.get("step"), "world": found.get("world"), "meta": found.get("meta"),
            "shards": [hashlib.sha256(bytes(b)).hexdigest()[:12] for b in found.get("shards") or []]}


def scenario_store_example(mods):
    store = mods("store")
    fs = simfs.FS()
    for s in (10, 20, 30, 35, 40, 50, 60):
        store.save(fs, s, [b"rank0-%d" % s, b"rank1-%d" % s], {"step": s})
    fs.delete("ckpt/step-00000035/MANIFEST.json")
    fs.put("ckpt/step-00000060/MANIFEST.json", b'{"step": 60, "wor')
    fs.put("ckpt/PINNED", b"20\n")
    deleted = _call(store.gc, fs, {"keep_last": 2, "milestone_every": 25})
    return {"deleted": deleted, "latest": _digest(_call(store.load_latest, fs, raw=True)), "objects": fs.list("ckpt/")}


def scenario_store_ops(mods, seed, n_ops):
    store = mods("store")
    r = random.Random(f"store:{seed}")
    fs = simfs.FS()
    log, step = [], 0
    for _ in range(n_ops):
        fs.restart(r.randrange(1, 14) if r.random() < 0.3 else None)
        op = r.choice(["save", "save", "save", "gc", "gc", "load", "load", "pin", "break", "junk"])
        try:
            if op == "save":
                step = max(1, step + r.choice([-6, 0, 2, 4, 4, 8]))
                world = r.randrange(1, 5)
                shards = [bytes(r.randrange(256) for _ in range(r.randrange(0, 9))) for _ in range(world)]
                got = store.save(fs, step, shards, {"step": step, "note": r.randrange(9)})
            elif op == "gc":
                got = _call(store.gc, fs, {"keep_last": r.randrange(0, 4), "milestone_every": r.choice([0, 4, 8, 12])})
            elif op == "load":
                got = _digest(_call(store.load_latest, fs, raw=True))
            elif op == "pin":
                got = fs.put("ckpt/PINNED", "\n".join(r.choice([str(r.randrange(0, 40, 2)), " 8 ", "", "x1", "-4", "1e2"]) for _ in range(3)).encode())
            elif op == "break":
                victims = [p for p in fs.list("ckpt/step-")]
                if victims:
                    path = r.choice(victims)
                    if r.random() < 0.5:
                        fs.delete(path)
                    else:
                        fs.put(path, fs.get(path)[:-1] + b"#")
                got = None
            else:
                got = fs.put(r.choice(["ckpt/LATEST", "ckpt/step-00000099/notes.txt", "ckpt/README", f"ckpt/step-{step + 2:08d}/MANIFEST.json"]),
                             r.choice([b"99", b"{}", b"hello", str(step + 2).encode()]))
            log.append([op, got])
        except simfs.Crash as exc:
            log.append([op, "died", str(exc)])
        log.append(sorted(fs.objects))
    fs.restart(None)
    log.append(_digest(_call(store.load_latest, fs, raw=True)))
    return log


# ---- whole training jobs ---------------------------------------------------------------------------------
def scenario_system(mods, seed, jobs):
    r = random.Random(f"system:{seed}")
    worlds = [r.choice([1, 2, 3, 4, 6]) for _ in range(jobs)]
    deaths = [r.choice([["step", r.randrange(0, 40)], ["op", r.randrange(1, 90)], ["op", r.randrange(1, 12)]]) for _ in range(jobs - 1)]
    return train.episode(mods, seed, worlds, deaths)
