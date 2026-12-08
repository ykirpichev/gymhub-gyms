#!/bin/bash
# Part "node": refuse tokens below the highest seen, validate, bind all or nothing, idempotent retries, fence op.
set -e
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
        if any(self.owner[g] is not None for g in gpus):
            return "busy"
        for g in gpus:
            self.owner[g] = job
        return "ok"

    def holder(self, gpu):
        return self.owner[gpu]

    def jobs(self):
        out = {}
        for g, job in enumerate(self.owner):
            if job is not None:
                out.setdefault(job, []).append(g)
        return out
PY
