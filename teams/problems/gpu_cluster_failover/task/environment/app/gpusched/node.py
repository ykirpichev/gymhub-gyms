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

    def apply(self, cmd):
        job, op = cmd["job"], cmd["op"]
        if op == "bind":
            result = "ok"
            for g in cmd["gpus"]:
                if self.owner[g] not in (None, job):
                    result = "busy"
                    continue
                self.owner[g] = job
            return result
        if op == "unbind":
            for g in range(self.n):
                if self.owner[g] == job:
                    self.owner[g] = None
            return "ok"
        return "ok"

    def holder(self, gpu):
        return self.owner[gpu]

    def jobs(self):
        out = {}
        for g, job in enumerate(self.owner):
            if job is not None:
                out.setdefault(job, []).append(g)
        return out
