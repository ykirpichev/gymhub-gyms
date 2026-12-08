"""Every check of this task, as scenarios: scenario_<name>(mods, *args) -> observations (JSON).

The hidden check runs each scenario twice, against your code and against its reference, and compares the
observations; cases.json (hidden) picks the arguments, and examples.json holds public ones with their
expected results (python3 check.py runs them). A part's scenarios touch only that part's module, so each
part is scored on its own. The system scenario runs the whole cluster (two replicas, failovers, delayed
messages) with all four parts.
"""
import copy
import importlib
import json
import random

from sim import cluster, coord  # noqa: F401  (imported before /app is on the path)

PACKAGE = "gpusched"
PART_WEIGHTS = {"lease": 0.2, "node": 0.2, "placement": 0.2, "quota": 0.2}
SYSTEM_WEIGHT = 0.2


class Loader:
    def __call__(self, name):
        return importlib.import_module(f"{PACKAGE}.{name}")


def _call(fn, *args):
    try:
        return json.loads(json.dumps(fn(*args)))
    except Exception as exc:  # noqa: BLE001  (which exception is part of the contract)
        return {"raised": type(exc).__name__}


# ---- lease ----------------------------------------------------------------------------------------------
class _Racy:
    """The store, with another replica sometimes writing between our read and our cas."""

    def __init__(self, store, r):
        self.store, self.r, self.raced, self.clock = store, r, 0, 0

    def get(self, key):
        got = self.store.get(key)
        if self.r.random() < 0.12:
            version, value = self.store.get(key)
            token = (value or {}).get("token", 0)
            self.store.cas(key, version, {"holder": "zeta", "expires": self.clock + self.r.randrange(-3, 4), "token": token + 1})
            self.raced += 1
        return got

    def cas(self, key, version, value):
        return self.store.cas(key, version, value)


def scenario_lease_cases(mods, seed, n):
    lease = mods("lease")
    r = random.Random(f"lease:{seed}")
    store = coord.Coord()
    racy = _Racy(store, r)
    clock = 0
    log = []
    for _ in range(n):
        clock += r.choice([0, 1, 1, 2, 3, 7])
        racy.clock = clock
        me = r.choice(["alpha", "beta", "gamma"])
        now = clock + r.choice([-2, -1, 0, 0, 1, 2])
        ttl = r.choice([3, 5, 6])
        got = _call(lease.acquire, racy, me, now, ttl)
        version, value = store.get("lease")
        log.append([me, now, ttl, got, version, value])
        held = copy.deepcopy(value)
        log.append(["leader", [_call(lease.still_leader, copy.deepcopy(held), who, now + d, skew)
                               for who in ("alpha", "beta") for d in (-1, 0, 1, 3) for skew in (0, 2)]])
    log.append(["none", _call(lease.still_leader, None, "alpha", 0, 0)])
    return log


# ---- node -----------------------------------------------------------------------------------------------
def scenario_node_cases(mods, seed, n):
    node = mods("node").Node(8)
    r = random.Random(f"node:{seed}")
    token, log = 1, []
    for _ in range(n):
        token += r.choice([0, 0, 0, 0, 0, 1])
        sent = token - r.choice([1, 2]) if r.random() < 0.15 else token
        op = r.choice(["bind", "bind", "bind", "unbind", "unbind", "fence", "drop"])
        job = r.choice(["a", "b", "c", "d"])
        size = r.choice([1, 1, 2, 2, 4, 8])
        start = r.randrange(0, 8)
        gpus = r.choice([[g % 8 for g in range(start, start + size)], [start, start], [], [9], [-1], [start]])
        cmd = {"token": "x" if r.random() < 0.02 else sent, "op": op, "job": job, "gpus": gpus}
        log.append([cmd, _call(node.apply, copy.deepcopy(cmd)), _call(node.jobs), [_call(node.holder, g) for g in range(8)]])
    return log


# ---- placement ------------------------------------------------------------------------------------------
EXAMPLE = {"n0": [1, 2, 3, 6, 7], "n1": [0, 1, 2, 3, 4, 5, 6, 7], "n2": [4, 5]}


def _place(mods, n, nodes, racks):
    args = copy.deepcopy([n, nodes, racks])
    got = _call(mods("placement").place, *copy.deepcopy(args))
    if isinstance(got, dict) and "raised" not in got:
        got = {k: sorted(v) for k, v in got.items()}
    return got


def scenario_placement_examples(mods):
    racks = {"n0": "r0", "n1": "r0", "n2": "r1"}
    out = [_place(mods, n, EXAMPLE, racks) for n in (1, 2, 4, 8)]
    out += [_place(mods, n, {"n0": [1, 2, 3, 6, 7]}, racks) for n in (1, 2)]
    return out


def scenario_placement_cases(mods, seed, n):
    r = random.Random(f"placement:{seed}")
    out = []
    for _ in range(n):
        names = sorted(r.sample([f"n{i}" for i in range(12)], r.randrange(1, 9)))
        racks = {name: r.choice(["r0", "r1", "r2"]) for name in names}
        nodes = {}
        for name in names:
            busy = r.random()
            free = [g for g in range(8) if r.random() > busy * 0.8]
            r.shuffle(free)
            nodes[name] = free
        size = r.choice([1, 1, 2, 2, 4, 4, 8, 16, 16, 24, 3, 12, 0])
        out.append(_place(mods, size, nodes, racks))
    return out


# ---- quota ----------------------------------------------------------------------------------------------
def scenario_quota_cases(mods, seed, n):
    quota = mods("quota")
    r = random.Random(f"quota:{seed}")
    out = []
    for _ in range(n):
        teams = ["blue", "green", "red", "teal"][:r.randrange(2, 5)]
        guarantees = {t: r.choice([0, 4, 8, 16, 24]) for t in teams if r.random() < 0.9}
        running = [{"id": f"j{i:02d}", "team": r.choice(teams), "gpus": r.choice([1, 2, 4, 8]), "started": r.randrange(0, 20)}
                   for i in r.sample(range(60), r.randrange(0, 12))]
        team = r.choice(teams)
        args = [running, guarantees, team, r.choice([1, 2, 4, 8, 16]), r.randrange(0, 4)]
        before = json.dumps(args)
        out.append([_call(quota.victims, *args), json.dumps(args) == before])
    return out


# ---- the whole cluster -----------------------------------------------------------------------------------
def scenario_system(mods, seed, count):
    return cluster.Cluster(mods, seed, count).run()


def judge_system(observed, seed, count):
    problems = []
    if observed.get("violations"):
        problems.append(f"machines still hold GPUs for jobs that are not running there: {observed['violations'][:2]}")
    if any(j["state"] != "done" for j in observed.get("jobs", [])):
        problems.append("not every job finished")
    return problems
