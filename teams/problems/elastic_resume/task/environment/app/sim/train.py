"""The training job (shared; nobody's part, and the hidden check uses its own copy).

A data-parallel job over `world` ranks, run in one process: each step every rank takes its micro-batches
(data), the gradient sums are all-reduced, clipped (optim), and each rank updates its own slice of the
flat parameters and momentum (shard, optim). Every `every` steps it saves a checkpoint and retires old
ones (store). Jobs die (sim.fs.Crash): in the middle of a step, a save or a gc. The next job, possibly on a
different number of ranks, resumes from the newest valid checkpoint and reshards it. With every part
right, the final weights are bit-identical to one uninterrupted run on one rank."""
import json

from sim import model
from sim.fs import FS, Crash

CONFIG = {
    "align": 4,
    "data": {"n_samples": 37, "seed": 5, "global_batch": 12, "micro_batch": 1},
    "optim": {"peak": 30000, "min": 3000, "warmup": 6, "total_steps": 40, "beta": [9, 10], "wd": [1, 1000], "lr_den": 1000000},
    "max_norm_sq": 1 << 50,
    "every": 4,
    "policy": {"keep_last": 2, "milestone_every": 12},
}


class Job:
    def __init__(self, mods, fs, world, cfg=CONFIG, seed=0):
        self.m, self.fs, self.world, self.cfg, self.seed = mods, fs, world, cfg, seed
        self.data = model.samples(seed, cfg["data"]["n_samples"])
        self.ranges = [mods("shard").shard_range(model.TOTAL, world, r, cfg["align"]) for r in range(world)]

    def fresh(self):
        params = model.init_params(self.seed)
        return 0, [params[a:b] for a, b in self.ranges], [[0] * (b - a) for a, b in self.ranges]

    def resume(self):
        """(step, param shards, momentum shards) from the newest valid checkpoint, resharded to this world."""
        found = self.m("store").load_latest(self.fs)
        if not found:
            return None
        old = [json.loads(b) for b in found["shards"]]
        plan = self.m("shard").reshard_plan(model.TOTAL, found["world"], self.world, self.cfg["align"])
        params, moms = [], []
        for reads in plan:
            p, m = [], []
            for old_rank, offset, length in reads:
                p += old[old_rank]["p"][offset:offset + length]
                m += old[old_rank]["m"][offset:offset + length]
            params.append(p)
            moms.append(m)
        for (a, b), p in zip(self.ranges, params):
            if len(p) != b - a:
                raise ValueError(f"resharding gave a slice of {len(p)} elements, the rank owns {b - a}")
        return found["step"], params, moms

    def run(self, until, die_at_step=None):
        shard, optim, data, store = self.m("shard"), self.m("optim"), self.m("data"), self.m("store")
        state = self.resume() or self.fresh()
        step, params, moms = state
        resumed_from = step
        g_size = self.cfg["data"]["global_batch"]
        masks = [shard.decay_mask(model.LAYOUT, a, b) for a, b in self.ranges]
        while step < until:
            if die_at_step == step:
                raise Crash(f"died at step {step}")
            full = [x for p in params for x in p]
            total = [0] * model.TOTAL
            for rank in range(self.world):
                for micro in data.batch_for(step, rank, self.world, self.cfg["data"]):
                    g = model.grad_sum(full, [self.data[i] for i in micro])
                    total = [t + x for t, x in zip(total, g)]
            grads = [t // g_size for t in total]
            scale = optim.clip_scale(sum(x * x for x in grads), self.cfg["max_norm_sq"])
            grads = [(x * scale) >> 16 for x in grads]
            lr = optim.lr_at(step, self.cfg["optim"])
            for rank, (a, b) in enumerate(self.ranges):
                params[rank], moms[rank] = optim.step(list(params[rank]), list(moms[rank]), grads[a:b], list(masks[rank]), lr, self.cfg["optim"])
            step += 1
            if step % self.cfg["every"] == 0:
                shards = [json.dumps({"p": p, "m": m}).encode() for p, m in zip(params, moms)]
                store.save(self.fs, step, shards, {"step": step, "world": self.world})
                store.gc(self.fs, dict(self.cfg["policy"]))
        return {"resumed_from": resumed_from, "params": [x for p in params for x in p], "moms": [x for m in moms for x in m]}


def episode(mods, seed, worlds, deaths, until=40):
    """Jobs on worlds[0], worlds[1], ... until one finishes. deaths[i] says how job i dies: ["step", n]
    (at the start of step n), ["op", n] (on its n-th storage operation) or None (it does not die)."""
    fs = FS()
    fs.put("ckpt/PINNED", b"8\nnot-a-step\n")
    history = []
    for i, world in enumerate(worlds):
        death = deaths[i] if i < len(deaths) else None
        fs.restart(death[1] if death and death[0] == "op" else None)
        job = Job(mods, fs, world, seed=seed)
        try:
            out = job.run(until, die_at_step=death[1] if death and death[0] == "step" else None)
        except Crash as exc:
            history.append({"world": world, "died": str(exc)})
            continue
        history.append({"world": world, "resumed_from": out["resumed_from"], "finished": True})
        fs.restart(None)
        return {"history": history, "params": out["params"], "moms": out["moms"],
                "objects": fs.list("ckpt/"), "latest": fs.get("ckpt/LATEST").decode()}
    return {"history": history, "unfinished": True}
