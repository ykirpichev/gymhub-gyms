from gymkit.spec import Problem

import heapq
import math
import random


class _Service:
    """Clients calling one service, as a deterministic discrete-event simulation (time in seconds)."""

    def __init__(self, seed, rate, duration, workers, mean_s, slowdowns, deadline, client, admission, loss):
        self.arrivals = random.Random(seed)
        self.service = random.Random(seed * 7919 + 1)
        self.lost = random.Random(seed * 104729 + 3)
        self.rate, self.duration, self.workers, self.mean = rate, duration, workers, mean_s
        self.slowdowns, self.deadline, self.loss = slowdowns, deadline, loss
        self.client, self.admission = client, admission
        self.events, self.seq = [], 0
        self.queue, self.head, self.busy = [], 0, 0
        self.requests, self.attempts = {}, 0

    def push(self, t, kind, data):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, data))

    def factor(self, t):
        for start, end, k in self.slowdowns:
            if start <= t < end:
                return k
        return 1.0

    def run(self):
        t, rid = 0.0, 0
        while True:
            t += self.arrivals.expovariate(self.rate)
            if t >= self.duration:
                break
            self.push(t, "arrive", rid)
            rid += 1
        while self.events:
            now, _, kind, data = heapq.heappop(self.events)
            getattr(self, "on_" + kind)(now, data)
        return self

    def on_arrive(self, now, rid):
        self.requests[rid] = {"start": now, "done": None, "attempt": 0, "live": None}
        self.send(now, rid)

    def send(self, now, rid):
        r = self.requests[rid]
        end = r["start"] + self.deadline
        if now >= end:
            return
        k = r["attempt"]
        timeout = min(float(self.client.timeout(k)), end - now)
        if not timeout > 0:
            raise ValueError(f"timeout({k}) must be a positive number of seconds")
        self.attempts += 1
        aid = (rid, k)
        r["live"] = aid
        self.push(now + timeout, "fail", aid)
        if self.admission is not None and not self.admission.on_arrival(now, len(self.queue) - self.head, self.busy):
            self.push(now + 0.0005, "fail", aid)  # a fast rejection
            return
        self.queue.append((now, aid, end))
        self.start_work(now)

    def start_work(self, now):
        while self.busy < self.workers and self.head < len(self.queue):
            enqueued, aid, end = self.queue[self.head]
            self.head += 1
            if self.admission is not None and not self.admission.on_dequeue(now, enqueued, end):
                self.push(now + 0.0005, "fail", aid)
                continue
            self.busy += 1
            self.push(now + self.service.expovariate(1 / (self.mean * self.factor(now))), "finish", aid)
        if self.head > 4096 and self.head * 2 > len(self.queue):
            self.queue, self.head = self.queue[self.head:], 0

    def on_finish(self, now, aid):
        self.busy -= 1
        self.start_work(now)
        if self.lost.random() < self.loss:
            return  # the response is lost; the client sees only its timeout
        r = self.requests[aid[0]]
        if r["live"] == aid and r["done"] is None:
            r["done"], r["live"] = now, None
            self.client.on_success(now)

    def on_fail(self, now, aid):
        rid, k = aid
        r = self.requests[rid]
        if r["live"] != aid or r["done"] is not None:
            return
        r["live"] = None
        self.client.on_failure(now)
        delay = self.client.next_retry(now, k + 1)
        if delay is None:
            return
        r["attempt"] = k + 1
        self.push(now + max(0.0, float(delay)), "retry", rid)

    def on_retry(self, now, rid):
        self.send(now, rid)

    def window(self, start, end):
        chosen = [r for r in self.requests.values() if start <= r["start"] < end]
        ok = sorted(r["done"] - r["start"] for r in chosen if r["done"] is not None)
        good = len(ok) / max(1, len(chosen))
        p99 = ok[max(0, math.ceil(0.99 * len(ok)) - 1)] if ok else None
        return round(good, 4), None if p99 is None else round(p99 * 1000, 1)


TARGETS = {"slow_goodput": 0.50, "slow_p99_ms": 300.0, "slower_goodput": 0.24, "slower_p99_ms": 450.0,
           "recovered_goodput": 0.99, "recovered_p99_ms": 100.0}


class _Client:
    """A well-behaved client: 500 ms per attempt, up to 2 retries from a small budget, jittered backoff."""

    def __init__(self, rng):
        self.rng = rng
        self.tokens = 10.0

    def timeout(self, attempt):
        return 0.5

    def on_success(self, now):
        self.tokens = min(10.0, self.tokens + 0.1)

    def on_failure(self, now):
        pass

    def next_retry(self, now, attempt):
        if attempt > 2 or self.tokens < 1:
            return None
        self.tokens -= 1
        return self.rng.uniform(0, 0.05 * 2 ** attempt)


def _run(admission_class, seed):
    sim = _Service(seed, rate=700, duration=60.0, workers=10, mean_s=0.010,
                   slowdowns=[(10.0, 25.0, 2.5), (25.0, 40.0, 5.0)], deadline=1.0,
                   client=_Client(random.Random(seed + 1000)), admission=admission_class(), loss=0.0).run()
    slow, slow_p99 = sim.window(12.0, 25.0)
    slower, slower_p99 = sim.window(27.0, 40.0)
    good, p99 = sim.window(45.0, 60.0)
    return {"slow_goodput": slow, "slow_p99_ms": slow_p99, "slower_goodput": slower, "slower_p99_ms": slower_p99,
            "recovered_goodput": good, "recovered_p99_ms": p99}


class _Reference:
    def __init__(self):
        self.recent_wait = 0.0

    def on_arrival(self, now, queue_length, busy):
        return queue_length < 10 or self.recent_wait < 0.05

    def on_dequeue(self, now, enqueued_at, deadline):
        wait = now - enqueued_at
        self.recent_wait = 0.8 * self.recent_wait + 0.2 * wait
        return wait < 0.3


def reference(seed):
    return _run(_Reference, seed)


def call(module, args):
    if not hasattr(module, "Admission"):
        raise AttributeError("the solution does not define class Admission")
    return _run(module.Admission, *args)


def compare(got, want, case):
    problems = []
    phases = [("slow", "while the service is 2.5x slower (t = 12-25 s)"),
              ("slower", "while it is 5x slower (t = 27-40 s)"),
              ("recovered", "after it recovers (t = 45-60 s)")]
    for key, label in phases:
        good, p99 = got[f"{key}_goodput"], got[f"{key}_p99_ms"]
        if good < TARGETS[f"{key}_goodput"]:
            problems.append(f"{label}: {good:.1%} of requests succeeded, target {TARGETS[f'{key}_goodput']:.0%}")
        if p99 is None or p99 > TARGETS[f"{key}_p99_ms"]:
            problems.append(f"{label}: p99 of successes {p99} ms, target {TARGETS[f'{key}_p99_ms']:.0f} ms")
    if problems:
        raise AssertionError(f"seed {case['seed']}: " + "; ".join(problems) + f". Your run: {got}")


def functional_cases():
    return [{"_name": f"seed {seed}", "seed": seed} for seed in (1, 2, 3)]


def build():
    return Problem(
        slug="shed_load",
        title="Shed load at the server",
        difficulty="hard",
        summary="Write the server's admission policy so it keeps serving within the deadline while overloaded.",
        params=["seed"],
        reference=reference,
        functional_cases=functional_cases,
        compare=compare,
        call=call,
        tags=["load shedding", "admission control", "queues", "SLO"],
    )
