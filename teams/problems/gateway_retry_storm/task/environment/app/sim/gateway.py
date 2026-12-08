"""The inference gateway (shared; nobody's part, and the hidden check uses its own copy).

Requests arrive from tenants, pass the tenant's rate limit (limiter), go to a replica chosen by
prefix-affinity hashing with bounded loads (ring) among replicas whose circuit breaker lets traffic
through (breaker), and when an attempt fails the retry policy decides (retry). Replicas have bad minutes:
down, slow (timeouts), flaky (internal errors, sometimes after streaming a few tokens), and they refuse
work when full (overloaded)."""
import heapq
import random

REPLICAS = [f"r{i}" for i in range(6)]
SLOTS = 5
LIMITS = {"acme": {"capacity": 6000, "per_tick": 700}, "globex": {"capacity": 3000, "per_tick": 250},
          "initech": {"capacity": 9000, "per_tick": 900}}
CONFIG = {"vnodes": 8, "c": [5, 4], "breaker": [3, 4, 32], "budget": [50, 1, 10], "timeout": 8}


def workload(seed, count):
    r = random.Random(f"requests:{seed}")
    out, t = [], 0
    for i in range(count):
        t += r.choice((0, 0, 0, 0, 1, 1))
        tier = "interactive" if r.random() < 0.5 else "batch"
        out.append({"id": i, "tenant": r.choice(["acme", "acme", "globex", "initech", "hooli"]), "tier": tier,
                    "prefix": f"sys-{r.randrange(10)}", "prompt": r.randrange(50, 2000), "max_tokens": r.randrange(20, 600),
                    "arrival": t, "deadline": t + (30 if tier == "interactive" else 90), "idempotent": r.random() < 0.3})
    return out


def incidents(seed):
    r = random.Random(f"incidents:{seed}")
    out = {name: [] for name in REPLICAS}
    for _ in range(10):
        start = r.randrange(0, 120)
        out[r.choice(REPLICAS)].append([start, start + r.randrange(6, 30), r.choice(["down", "slow", "flaky", "flaky"])])
    return out


class Gateway:
    def __init__(self, mods, seed, count):
        self.m, self.seed = mods, seed
        self.requests = {q["id"]: dict(q, attempts=0, streamed=0, free_retries_used=0, tried=[], passed=False, result=None)
                         for q in workload(seed, count)}
        self.incidents = incidents(seed)
        self.ring = mods("ring").Ring(list(REPLICAS), CONFIG["vnodes"])
        self.limiter = mods("limiter").Limiter({k: dict(v) for k, v in LIMITS.items()})
        self.breakers = {name: mods("breaker").Breaker(*CONFIG["breaker"]) for name in REPLICAS}
        self.budget = mods("retry").Budget(*CONFIG["budget"])
        self.loads = {name: 0 for name in REPLICAS}
        self.events, self.seq = [], 0
        self.last_for_prefix, self.affinity = {}, 0
        self.opens = []

    def at(self, tick, kind, data):
        self.seq += 1
        heapq.heappush(self.events, (tick, self.seq, kind, data))

    def finish(self, q, t, how):
        q["result"] = [how, t]

    def mode(self, replica, t):
        for start, end, mode in self.incidents[replica]:
            if start <= t < end:
                return mode
        return "ok"

    def attempt(self, q, t):
        if t >= q["deadline"]:
            return self.finish(q, t, "deadline")
        if not q["passed"]:
            wait = self.limiter.take(q["tenant"], q["prompt"] + q["max_tokens"], t)
            if not isinstance(wait, int) or wait < -1:
                raise ValueError(f"limiter.take returned {wait!r}")
            if wait == -1:
                return self.finish(q, t, "too_large")
            if wait > 0:
                if t + wait >= q["deadline"]:
                    return self.finish(q, t, "rate_limited")
                return self.at(t + wait, "attempt", q["id"])
            q["passed"] = True
        open_now = {r for r in REPLICAS if self.breakers[r].state(t) == "open"}
        pool = [r for r in REPLICAS if r not in open_now]
        fresh = [r for r in pool if r not in q["tried"]]
        candidates = set(fresh or pool)
        while candidates:
            replica = self.ring.pick(q["prefix"], dict(self.loads), sorted(candidates), *CONFIG["c"])
            if replica is None:
                break
            if replica not in candidates:
                raise ValueError(f"ring.pick chose {replica!r}, which is not up")
            verdict = self.breakers[replica].allow(t)
            if verdict == "no":
                candidates.discard(replica)
                continue
            return self.dispatch(q, t, replica, verdict == "probe")
        if t + 1 >= q["deadline"]:
            return self.finish(q, t, "no_replica")
        self.at(t + 1, "attempt", q["id"])

    def dispatch(self, q, t, replica, probe):
        q["attempts"] += 1
        q["tried"].append(replica)
        if self.last_for_prefix.get(q["prefix"]) == replica:
            self.affinity += 1
        self.last_for_prefix[q["prefix"]] = replica
        r = random.Random(f"{self.seed}:{q['id']}:{q['attempts']}:{replica}")
        duration = 2 + q["max_tokens"] // 100
        mode = self.mode(replica, t)
        if self.loads[replica] >= SLOTS:
            outcome = (False, "overloaded", t + 1, 0, 3)
        elif mode == "down":
            outcome = (False, "unavailable", t + 1, 0, None)
        elif mode == "slow":
            outcome = (False, "timeout", t + CONFIG["timeout"], 0, None)
        elif (mode == "flaky" and r.random() < 0.6) or r.random() < 0.03:
            outcome = (False, "internal", t + 2, r.choice([0, 0, 0, 4]), None)
        else:
            outcome = (True, None, t + duration, 0, None)
        self.loads[replica] += 1
        self.at(outcome[2], "done", [q["id"], replica, probe, outcome])

    def done(self, q, t, replica, probe, outcome):
        ok, kind, _at, streamed, retry_after = outcome
        self.loads[replica] -= 1
        before = self.breakers[replica].state(t)
        self.breakers[replica].record(ok, t, probe)
        if before != "open" and self.breakers[replica].state(t) == "open":
            self.opens.append([t, replica])
        if ok:
            return self.finish(q, t, "ok")
        q["streamed"] += streamed
        view = {k: q[k] for k in ("id", "tier", "attempts", "deadline", "streamed", "idempotent", "free_retries_used")}
        error = {"kind": kind, "retry_after": retry_after, "replica": replica}
        d = self.m("retry").decide(dict(view), dict(error), t, self.budget)
        if not isinstance(d, dict) or not d.get("retry"):
            return self.finish(q, t, kind)
        if not isinstance(d.get("at"), int) or d["at"] <= t:
            raise ValueError(f"retry.decide returned {d!r}")
        if not d.get("paid"):
            q["free_retries_used"] += 1
        self.at(d["at"], "attempt", q["id"])

    def run(self):
        for q in self.requests.values():
            self.at(q["arrival"], "arrive", q["id"])
        while self.events:
            t, _seq, kind, data = heapq.heappop(self.events)
            if kind == "arrive":
                self.budget.deposit()
                self.attempt(self.requests[data], t)
            elif kind == "attempt":
                self.attempt(self.requests[data], t)
            else:
                self.done(self.requests[data[0]], t, *data[1:])
        results = [[q["id"], *q["result"], q["attempts"], q["tried"]] for q in self.requests.values()]
        counts = {}
        for _id, how, *_rest in results:
            counts[how] = counts.get(how, 0) + 1
        return {"requests": results, "outcomes": dict(sorted(counts.items())), "affinity": self.affinity,
                "opens": self.opens, "budget": self.budget.level()}
