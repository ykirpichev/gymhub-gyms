"""The GPU cluster (shared; nobody's part, and the hidden check uses its own copy).

Two scheduler replicas share a coordination store and take turns as leader through the lease (lease).
The leader finishes jobs, places waiting ones (placement), preempts borrowed GPUs for teams under their
guarantee (quota), records its decisions in the job table (fenced by the store) and sends bind/unbind
commands to the machines' agents (node), which apply them when they arrive. Replicas' clocks are skewed,
and now and then the leader stalls (a long GC pause): it stops renewing, the messages it sent just before
arrive late, and the other replica takes over. Stale commands must bounce off the fencing tokens."""
import random

from sim.coord import Coord

RACKS = {"n0": "r0", "n1": "r0", "n2": "r0", "n3": "r1", "n4": "r1", "n5": "r1"}
GUARANTEES = {"blue": 16, "green": 16, "red": 16}
CONFIG = {"ttl": 6, "skew": 2, "ticks": 600}


def workload(seed, count):
    r = random.Random(f"jobs:{seed}")
    jobs, t = [], 0
    for i in range(count):
        t += r.choice((0, 1, 1, 2, 3, 4))
        jobs.append({"id": f"j{i:03d}", "team": r.choice(["blue", "blue", "green", "red", "red", "red"]),
                     "gpus": r.choice((1, 1, 2, 2, 4, 4, 8, 8, 16)), "arrival": t, "duration": r.randrange(4, 30)})
    return jobs


class Cluster:
    def __init__(self, mods, seed, count):
        self.m = mods
        self.r = random.Random(f"cluster:{seed}")
        self.coord = Coord()
        self.nodes = {name: mods("node").Node(8) for name in RACKS}
        self.jobs = {j["id"]: dict(j, state="waiting", placed=None, started=None, done=None, preempted=0, binds=0)
                     for j in workload(seed, count)}
        self.replicas = [{"name": "alpha", "skew": 0, "paused_until": -1},
                         {"name": "beta", "skew": self.r.choice((-2, -1, 1, 2)), "paused_until": -1}]
        self.pauses = sorted(self.r.sample(range(10, 160), 4))
        self.inbox = []  # [deliver_at, seq, node, cmd]
        self.seq = 0
        self.channels = {}
        self.log = {"leaders": [], "deliveries": [], "rejected_writes": 0}

    # ---- messages ---------------------------------------------------------------------------------
    def send(self, t, delay, node, cmd, sender):
        """One TCP connection per (replica, node): messages on it arrive in order."""
        self.seq += 1
        at = max(t + delay, self.channels.get((sender, node), 0))
        self.channels[(sender, node)] = at
        self.inbox.append([at, self.seq, node, cmd])

    def deliver(self, t):
        due = sorted(m for m in self.inbox if m[0] <= t)
        self.inbox = [m for m in self.inbox if m[0] > t]
        for _at, _seq, node, cmd in due:
            result = self.nodes[node].apply(dict(cmd, gpus=list(cmd["gpus"])))
            self.log["deliveries"].append([t, node, cmd["op"], cmd["job"], cmd["token"], result])

    # ---- the job table, fenced by the store -----------------------------------------------------------
    def write(self, token, job_id, **fields):
        if token != self.coord.token():
            self.log["rejected_writes"] += 1
            return False
        self.jobs[job_id].update(fields)
        return True

    def free_view(self):
        free = {n: set(range(8)) for n in RACKS}
        for job in self.jobs.values():
            if job["state"] == "running":
                for node, gpus in job["placed"].items():
                    free[node] -= set(gpus)
        return {n: sorted(g) for n, g in free.items()}

    # ---- a replica's turn -------------------------------------------------------------------------------
    def turn(self, rep, t):
        lease = self.m("lease")
        if t < rep["paused_until"]:
            return
        now = t + rep["skew"]
        token = lease.acquire(self.coord, rep["name"], now, CONFIG["ttl"])
        _version, value = self.coord.get("lease")
        if not lease.still_leader(value, rep["name"], now, CONFIG["skew"]):
            return
        if token is not None and token != rep.get("token"):
            rep["token"] = token
            self.log["leaders"].append([t, rep["name"], token])
            for node in sorted(RACKS):  # a new leader fences every machine before it acts
                self.send(t, 0, node, {"token": token, "op": "fence", "job": "", "gpus": []}, rep["name"])
        delay = 0
        if self.pauses and t >= self.pauses[0]:
            self.pauses.pop(0)
            pause = self.r.randrange(7, 13)
            rep["paused_until"] = t + pause
            delay = pause  # what it sends now sits in a socket buffer for the whole pause
        self.act(rep, t, delay)

    def act(self, rep, t, delay):
        token = rep["token"]
        placement, quota = self.m("placement"), self.m("quota")
        cmd = lambda op, job, gpus: {"token": token, "op": op, "job": job, "gpus": list(gpus)}  # noqa: E731
        for job in sorted(self.jobs.values(), key=lambda j: j["id"]):
            placed = dict(job["placed"] or {})
            if job["state"] == "running" and t - job["started"] >= job["duration"]:
                if not self.write(token, job["id"], state="done", done=t):
                    return
                for node in sorted(placed):
                    self.send(t, delay or self.r.randrange(0, 2), node, cmd("unbind", job["id"], []), rep["name"])
            elif job["state"] == "running" and t - job["started"] >= 3:
                held = {n: self.nodes[n].jobs().get(job["id"], []) for n in job["placed"]}
                if held != {n: sorted(g) for n, g in job["placed"].items()}:
                    # the binds were lost or refused: clean up and queue it again
                    if not self.write(token, job["id"], state="waiting", placed=None, started=None):
                        return
                    for node in sorted(placed):
                        self.send(t, delay or self.r.randrange(0, 2), node, cmd("unbind", job["id"], []), rep["name"])
        for node in sorted(RACKS):  # orphans: GPUs a machine holds for a job the table does not run there
            for job_id, gpus in sorted(self.nodes[node].jobs().items()):
                j = self.jobs.get(job_id)
                if not j or j["state"] != "running" or sorted((j["placed"] or {}).get(node, [])) != gpus:
                    self.send(t, delay or self.r.randrange(0, 2), node, cmd("unbind", job_id, []), rep["name"])
        waiting = sorted((j for j in self.jobs.values() if j["state"] == "waiting" and j["arrival"] <= t),
                         key=lambda j: (j["arrival"], j["id"]))
        for job in waiting:
            free = self.free_view()
            spot = placement.place(job["gpus"], {n: list(g) for n, g in free.items()}, dict(RACKS))
            if spot is None:
                running = [{"id": j["id"], "team": j["team"], "gpus": j["gpus"], "started": j["started"]}
                           for j in sorted(self.jobs.values(), key=lambda j: j["id"]) if j["state"] == "running"]
                out = quota.victims(running, dict(GUARANTEES), job["team"], job["gpus"], sum(len(g) for g in free.values()))
                if out:
                    # preempt only if the job then really fits (shape and rack, not just the count)
                    after = {n: set(g) for n, g in free.items()}
                    for victim in out:
                        for node, gpus in (self.jobs.get(victim, {}).get("placed") or {}).items():
                            after[node] |= set(gpus)
                    if placement.place(job["gpus"], {n: sorted(g) for n, g in after.items()}, dict(RACKS)) is None:
                        out = []
                for victim in out or []:
                    v = self.jobs[victim]
                    if v["state"] != "running":
                        raise ValueError(f"quota.victims named {victim}, which is not running")
                    v_placed = dict(v["placed"])
                    if not self.write(token, victim, state="waiting", placed=None, started=None, preempted=v["preempted"] + 1):
                        return
                    for node in sorted(v_placed):
                        self.send(t, delay or self.r.randrange(0, 2), node, cmd("unbind", victim, []), rep["name"])
                if out:
                    free = self.free_view()
                    spot = placement.place(job["gpus"], {n: list(g) for n, g in free.items()}, dict(RACKS))
            if spot is None:
                continue
            for node, gpus in spot.items():
                if node not in RACKS or not set(gpus) <= set(free[node]):
                    raise ValueError(f"placement put {job['id']} on GPUs that are not free: {spot}")
            if sum(len(g) for g in spot.values()) != job["gpus"]:
                raise ValueError(f"placement gave {job['id']} the wrong number of GPUs: {spot}")
            if not self.write(token, job["id"], state="running", placed={n: list(g) for n, g in spot.items()},
                              started=t, binds=job["binds"] + 1):
                return
            for node in sorted(spot):
                self.send(t, delay or self.r.randrange(0, 2), node, cmd("bind", job["id"], spot[node]), rep["name"])

    def run(self):
        for t in range(CONFIG["ticks"]):
            self.deliver(t)
            for rep in self.replicas:
                self.turn(rep, t)
            if all(j["state"] == "done" for j in self.jobs.values()) and not self.inbox:
                break
        doubles = self.check_nodes()
        return {
            "ticks": t,
            "jobs": [{k: j[k] for k in ("id", "state", "done", "preempted", "binds")} for j in sorted(self.jobs.values(), key=lambda j: j["id"])],
            "leaders": self.log["leaders"],
            "refused": sorted({(d[2], d[5]) for d in self.log["deliveries"] if d[5] != "ok"}),
            "deliveries": len(self.log["deliveries"]),
            "rejected_writes": self.log["rejected_writes"],
            "left_bound": {n: node.jobs() for n, node in self.nodes.items() if node.jobs()},
            "violations": doubles,
        }

    def check_nodes(self):
        """GPUs a node holds for a job the table does not have running there (a stale command got in)."""
        out = []
        for name, node in self.nodes.items():
            for job, gpus in sorted(node.jobs().items()):
                j = self.jobs.get(job)
                if not j or j["state"] != "running" or sorted(j["placed"].get(name, [])) != gpus:
                    out.append([name, job, gpus])
        return out
