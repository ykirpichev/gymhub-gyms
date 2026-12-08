#!/bin/bash
# Wrong: every part right except node, which binds the free GPUs of a gang even when one is busy.
set -e
cat > /app/gpusched/lease.py <<'PY'
"""Leader lease (part: lease): at most one scheduler replica acts at a time, and every command it sends
carries a fencing token that only grows.

The lease lives in the coordination store under key "lease" as {"holder": str, "expires": int,
"token": int}. store.get(key) -> (version, value or None); store.cas(key, version, value) -> bool writes
only if the key's version is still `version` (0 for a key that does not exist yet). Times are the
caller's own clock, in ticks.

acquire(store, me, now, ttl) -> int | None
    Read the lease once, then decide:
      - no lease: create {"holder": me, "expires": now + ttl, "token": 1};
      - expired (now >= expires), whoever held it, me included: take it over with token + 1;
      - held by me and not expired: renew it: expires = now + ttl, same token;
      - held by someone else and not expired: return None.
    Write with one cas on the version read; if the cas fails, return None. On success return the token
    now held.
still_leader(lease, me, now, skew) -> bool
    May `me` act right now? Only if the lease (the value, or None) is held by me and now + skew < expires:
    clocks drift by up to `skew` ticks, so a holder stops acting that early.
"""


def acquire(store, me, now, ttl):
    version, lease = store.get("lease")
    if lease is None:
        new = {"holder": me, "expires": now + ttl, "token": 1}
    elif now >= lease["expires"]:
        new = {"holder": me, "expires": now + ttl, "token": lease["token"] + 1}
    elif lease["holder"] == me:
        new = {"holder": me, "expires": now + ttl, "token": lease["token"]}
    else:
        return None
    return new["token"] if store.cas("lease", version, new) else None


def still_leader(lease, me, now, skew):
    return bool(lease) and lease.get("holder") == me and now + skew < lease.get("expires", 0)
PY
cat > /app/gpusched/node.py <<'PY'
"""Node agent (part: node): the GPUs of one machine, changed only by fenced commands from the scheduler.

Node(n_gpus)
apply(cmd) -> "ok" | "stale" | "busy" | "bad"
    cmd: {"token": int, "op": "bind" | "unbind", "job": str, "gpus": [int]}.
    1. Fencing: a token lower than the highest token this node has seen is "stale" and changes nothing.
       Otherwise the token becomes the highest seen (even if the command then fails).
    2. bind: `gpus` must be a non-empty list of distinct GPU ids in range(n_gpus), else "bad". If the job
       already holds exactly these GPUs: "ok" (a retry). If it holds others: "bad". If any of them is held
       by another job: "busy", and nothing is bound (all or nothing). Otherwise bind them all: "ok".
    3. unbind: release every GPU the job holds (holding none is fine): "ok". `gpus` is ignored.
    4. fence: nothing but step 1 (a new leader announcing its token): "ok". `job` and `gpus` are ignored.
    Any other op: "bad".
holder(gpu) -> str | None
jobs() -> {job: sorted list of its GPUs}
"""


class Node:
    def __init__(self, n_gpus=8):
        self.n = n_gpus
        self.owner = [None] * n_gpus
        self.highest = 0

    def apply(self, cmd):
        token = cmd.get("token")
        if not isinstance(token, int) or token < self.highest:
            return "stale"
        self.highest = token
        job, op = cmd.get("job"), cmd.get("op")
        if op == "fence":
            return "ok"
        held = sorted(g for g in range(self.n) if self.owner[g] == job)
        if op == "unbind":
            for g in held:
                self.owner[g] = None
            return "ok"
        if op != "bind":
            return "bad"
        gpus = cmd.get("gpus")
        if not isinstance(gpus, list) or not gpus or len(set(gpus)) != len(gpus) \
                or not all(isinstance(g, int) and 0 <= g < self.n for g in gpus):
            return "bad"
        if held:
            return "ok" if held == sorted(gpus) else "bad"
        busy = False
        for g in gpus:
            if self.owner[g] is None:
                self.owner[g] = job
            else:
                busy = True
        return "busy" if busy else "ok"

    def holder(self, gpu):
        return self.owner[gpu]

    def jobs(self):
        out = {}
        for g, job in enumerate(self.owner):
            if job is not None:
                out.setdefault(job, []).append(g)
        return out
PY
cat > /app/gpusched/placement.py <<'PY'
"""Gang placement (part: placement): where a job's GPUs go. PLACEMENT.md is the contract.

place(n, nodes, rack_of) -> {node: [gpu ids]} | None
    n: GPUs the job needs; nodes: {node: [free GPU ids]} (8 GPUs per node, ids 0-7); rack_of: {node: rack}.
    None when the job cannot be placed now. ValueError for a size PLACEMENT.md does not allow.
    A pure function: it does not change its arguments.
"""


def _single(n, nodes):
    best = None
    for node in sorted(nodes):
        free = set(nodes[node])
        blocks = [list(range(s, s + n)) for s in range(0, 8, n) if all(g in free for g in range(s, s + n))]
        if blocks and (best is None or (len(free), node) < best[0]):
            best = ((len(free), node), node, blocks, free)
    if best is None:
        return None
    _key, node, blocks, free = best

    def buddy_free(block):
        if n == 8:
            return 0
        parent = 2 * n
        start = block[0] // parent * parent
        return sum(1 for g in range(start, start + parent) if g in free)

    return {node: min(blocks, key=lambda b: (buddy_free(b), b[0]))}


def place(n, nodes, rack_of):
    if n in (1, 2, 4, 8):
        return _single(n, nodes)
    if not isinstance(n, int) or n <= 8 or n % 8:
        raise ValueError(f"cannot place a job of {n} GPUs")
    whole = {}
    for node in sorted(nodes):
        if set(nodes[node]) >= set(range(8)):
            whole.setdefault(rack_of[node], []).append(node)
    fits = [(len(members), rack) for rack, members in whole.items() if len(members) >= n // 8]
    if not fits:
        return None
    _count, rack = min(fits)
    return {node: list(range(8)) for node in whole[rack][:n // 8]}
PY
cat > /app/gpusched/quota.py <<'PY'
"""Quota preemption (part: quota): when a team that is under its guarantee needs GPUs, which borrowed
jobs to preempt.

victims(running, guarantees, team, needed, free) -> list[str] | None
    running: [{"id", "team", "gpus", "started"}]; guarantees: {team: GPUs}; a team missing from it is
    guaranteed 0. `team` has a waiting job of `needed` GPUs; `free` GPUs are free in the cluster now.
    usage(T) = GPUs of T's running jobs.
    - If usage(team) + needed > guarantees[team]: the job is not covered by the guarantee: [].
    - If free >= needed: nothing to preempt: [].
    - Otherwise preempt one job at a time until free + freed >= needed. A job j of another team T may be
      taken only if usage(T) - j.gpus >= guarantees[T] (never push a team below its guarantee). Among
      those, take the one whose team is most over its guarantee (usage(T) - guarantees[T], largest; ties:
      smaller team name), then the most recently started (largest "started"; ties: larger id). Update
      usage after each one.
    - If the candidates run out before enough is freed: None (preempt nothing).
    Returns the ids in the order taken. A pure function.
"""


def victims(running, guarantees, team, needed, free):
    usage = {}
    for job in running:
        usage[job["team"]] = usage.get(job["team"], 0) + job["gpus"]
    if usage.get(team, 0) + needed > guarantees.get(team, 0) or free >= needed:
        return []
    left = [j for j in running if j["team"] != team]
    taken, freed = [], 0
    while free + freed < needed:
        candidates = [j for j in left if usage[j["team"]] - j["gpus"] >= guarantees.get(j["team"], 0)]
        if not candidates:
            return None
        over = {j["team"]: usage[j["team"]] - guarantees.get(j["team"], 0) for j in candidates}
        top = max(over.values())
        name = min(t for t, v in over.items() if v == top)
        job = max((j for j in candidates if j["team"] == name), key=lambda j: (j["started"], j["id"]))
        left.remove(job)
        taken.append(job["id"])
        usage[name] -= job["gpus"]
        freed += job["gpus"]
    return taken
PY
