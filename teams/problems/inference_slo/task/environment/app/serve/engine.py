"""The serving loop, simulated (shared: nobody owns it, and the fix is not in here).

A step takes 2 ms + 0.01 ms per prefill token + 0.05 ms per decoding request (times the worker's
slowdown). Each step:
admit arrivals, prefill a batch that fits in free KV memory, decode one token for every running
request (preempting the youngest when the cache is full), finish and cancel requests.
"""
from dataclasses import dataclass, field


@dataclass
class Request:
    id: int
    arrival: float  # ms
    prompt: int  # tokens
    max_new: int  # tokens to generate
    cancel_at: float | None = None  # the client gives up at this time (ms)
    generated: int = field(default=0, compare=False)


@dataclass
class Config:
    num_blocks: int = 2048
    block_size: int = 16
    max_batch_tokens: int = 4096
    max_queue: int = 256
    slowdown: float = 1.0  # an older GPU takes longer per step


def run(trace, cfg, Scheduler, BlockAllocator, Admission, OutOfBlocks):
    """Replays `trace` (Requests sorted by arrival). Returns the outcome; never trusts the parts'
    own accounting: it checks the allocator against the tokens it knows every request holds."""
    alloc = BlockAllocator(cfg.num_blocks, cfg.block_size)
    sched = Scheduler(cfg.max_batch_tokens)
    adm = Admission(cfg.max_queue, alloc, cfg.max_batch_tokens)
    running = {}  # id -> Request, in start order
    out = {"latencies": [], "waits": [], "rejected": 0, "cancelled": 0, "preempted": 0, "accounting_error": None,
           "unfinished": 0, "end_ms": 0.0}
    first_start = {}
    now, i, steps = 0.0, 0, 0
    ceil = lambda t: -(-t // cfg.block_size)  # noqa: E731

    held = {}  # id -> blocks the engine knows the request needs

    def check(where):
        total = sum(held.values())
        if out["accounting_error"] is None and alloc.free_blocks != cfg.num_blocks - total:
            out["accounting_error"] = f"{where} at {now:.0f} ms: free_blocks {alloc.free_blocks}, expected {cfg.num_blocks - total}"

    while i < len(trace) or len(sched) or running:
        steps += 1
        if steps > 400_000:
            break
        while i < len(trace) and trace[i].arrival <= now:
            req = trace[i]
            i += 1
            if adm.admit(req, len(sched)):
                sched.add(req)
            else:
                out["rejected"] += 1
        for req in [r for r in running.values() if r.cancel_at is not None and r.cancel_at <= now]:
            alloc.release(req.id)
            del running[req.id], held[req.id]
            out["cancelled"] += 1
        check("cancel")
        batch = sched.next_batch(alloc.free_blocks * cfg.block_size)
        prefill = 0
        for req in batch:
            if req.cancel_at is not None and req.cancel_at <= now:
                out["cancelled"] += 1  # gave up while waiting
                continue
            try:
                alloc.allocate(req.id, req.prompt + req.generated)
            except OutOfBlocks:
                sched.add(req)
                continue
            running[req.id] = req
            held[req.id] = ceil(req.prompt + req.generated)
            first_start.setdefault(req.id, now)
            prefill += req.prompt + req.generated
        check("prefill")
        for req in list(running.values()):
            while req.id in running:
                try:
                    alloc.grow(req.id, req.prompt + req.generated + 1)
                    req.generated += 1
                    held[req.id] = ceil(req.prompt + req.generated)
                    break
                except OutOfBlocks:  # recompute later: the youngest running request gives its blocks back
                    victim = list(running.values())[-1]
                    alloc.release(victim.id)
                    del running[victim.id], held[victim.id]
                    sched.add(victim)
                    out["preempted"] += 1
        check("decode")
        now += (2 + 0.01 * prefill + 0.05 * len(running)) * cfg.slowdown
        for req in [r for r in running.values() if r.generated >= r.max_new]:
            alloc.release(req.id)
            del running[req.id], held[req.id]
            out["latencies"].append(now - req.arrival)
            out["waits"].append(first_start[req.id] - req.arrival)
        check("finish")
        if not running and not batch and len(sched) and i >= len(trace):
            break  # nothing can ever run again
        if not running and not len(sched) and i < len(trace):
            now = max(now, trace[i].arrival)
    out["unfinished"] = len(sched) + len(running) + (len(trace) - i)
    out["end_ms"] = now
    out["leaked_blocks"] = cfg.num_blocks - alloc.free_blocks - sum(held.values())
    return out


def trace(seed, n=1500, rate_per_s=100.0):
    """A seeded day-in-the-life: mostly chat turns, some long documents, a few impossible requests,
    and impatient clients."""
    import random

    rng = random.Random(seed)
    t, reqs = 0.0, []
    for k in range(n):
        t += rng.expovariate(rate_per_s / 1000.0)
        roll = rng.random()
        if roll < 0.004:
            prompt, max_new = rng.randint(5000, 40000), rng.randint(50, 200)
        elif roll < 0.2:
            prompt, max_new = rng.randint(1500, 3500), rng.randint(50, 300)
        else:
            prompt, max_new = rng.randint(30, 400), rng.randint(20, 250)
        cancel_at = t + rng.uniform(800, 3000) if rng.random() < 0.08 else None
        reqs.append(Request(k, round(t, 3), prompt, max_new, cancel_at))
    return reqs


def flood(seed, rate_per_s=50.0, until_ms=20000.0):
    """A flood of short chat turns on a small cache, with a long document every 2.5 s."""
    import random

    rng = random.Random(seed)
    t, next_long, reqs = 0.0, 500.0, []
    while t < until_ms:
        t += rng.expovariate(rate_per_s / 1000.0)
        if t >= next_long:
            reqs.append(Request(len(reqs), round(next_long, 3), rng.randint(2000, 3000), rng.randint(50, 150)))
            next_long += 2500.0
        reqs.append(Request(len(reqs), round(t, 3), rng.randint(100, 300), rng.randint(60, 200)))
    return reqs


WORKERS = [Config(), Config(), Config(), Config(slowdown=1.6)]  # the fourth is an older GPU
FLOOD = Config(num_blocks=512)
