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


TARGETS = {"recovered_goodput": 0.995, "recovered_p99_ms": 400.0, "amplification": 1.10}


def _run(policy_class, seed):
    client = policy_class(random.Random(seed + 1000))
    sim = _Service(seed, rate=700, duration=60.0, workers=10, mean_s=0.010, slowdowns=[(20.0, 30.0, 2.0)],
                   deadline=1.0, client=client, admission=None, loss=0.02).run()
    good, p99 = sim.window(45.0, 60.0)
    overall, _ = sim.window(0.0, 60.0)
    return {"recovered_goodput": good, "recovered_p99_ms": p99,
            "amplification": round(sim.attempts / max(1, len(sim.requests)), 3), "overall_goodput": overall}


class _Reference:
    def __init__(self, rng):
        self.rng = rng
        self.tokens = 10.0

    def timeout(self, attempt):
        return 0.1

    def on_success(self, now):
        self.tokens = min(10.0, self.tokens + 0.1)

    def on_failure(self, now):
        pass

    def next_retry(self, now, attempt):
        if attempt > 2 or self.tokens < 1:
            return None
        self.tokens -= 1
        return self.rng.uniform(0, 0.05 * 2 ** attempt)


def reference(seed):
    return _run(_Reference, seed)


def call(module, args):
    if not hasattr(module, "RetryPolicy"):
        raise AttributeError("the solution does not define class RetryPolicy")
    return _run(module.RetryPolicy, *args)


def compare(got, want, case):
    problems = []
    if got["recovered_goodput"] < TARGETS["recovered_goodput"]:
        problems.append(f"after the slowdown (t = 45-60 s) only {got['recovered_goodput']:.2%} of requests succeeded "
                        f"within 1 s; the target is {TARGETS['recovered_goodput']:.1%}")
    p99 = got["recovered_p99_ms"]
    if p99 is None or p99 > TARGETS["recovered_p99_ms"]:
        problems.append(f"p99 latency after the slowdown is {p99} ms; the target is {TARGETS['recovered_p99_ms']:.0f} ms or less")
    if got["amplification"] > TARGETS["amplification"]:
        problems.append(f"{got['amplification']:.2f} attempts per request over the run; the budget is "
                        f"{TARGETS['amplification']:.2f}")
    if problems:
        raise AssertionError(f"seed {case['seed']}: " + "; ".join(problems) + f". Your run: {got}")


def functional_cases():
    return [{"_name": f"seed {seed}", "seed": seed} for seed in (1, 2, 3)]


def build():
    return Problem(
        slug="stop_retry_storm",
        title="Stop the retry storm",
        difficulty="hard",
        summary="Write a client retry policy that rides out lost responses and a slowdown without collapsing the service.",
        params=["seed"],
        reference=reference,
        functional_cases=functional_cases,
        compare=compare,
        call=call,
        tags=["retries", "timeouts", "metastable failure", "SLO"],
    )
