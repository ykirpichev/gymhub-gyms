import math
import random

from gymkit.spec import Problem

STEP_MS, PREFILL_MS, DECODE_MS = 6.0, 0.035, 0.06
KV_CAPACITY = 60000
TTFT_SLO_S, GAP_SLO_S, TARGET = 2.0, 0.150, 0.95


def _requests(seed, rate, duration):
    rng = random.Random(seed)
    out, t, i = [], 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            break
        if rng.random() < 0.2:
            prompt, output = rng.randint(3000, 8000), rng.randint(50, 200)
        else:
            prompt, output = rng.randint(100, 600), rng.randint(50, 300)
        out.append({"id": i, "arrival": t, "prompt": prompt, "output": output})
        i += 1
    return out


def _simulate(scheduler, seed, rate, duration=60.0, horizon=240.0):
    reqs = _requests(seed, rate, duration)
    state = {r["id"]: {"id": r["id"], "arrival": r["arrival"], "prompt": r["prompt"], "prefilled": 0, "generated": 0}
             for r in reqs}
    need = {r["id"]: r["prompt"] for r in reqs}
    output = {r["id"]: r["output"] for r in reqs}
    tokens = {r["id"]: [] for r in reqs}
    waiting, running = [], []
    nxt, now, preemptions, steps = 0, 0.0, 0, 0

    def kv(i):
        s = state[i]
        return s["prefilled"] + s["generated"] if s["prefilled"] >= need[i] else s["prefilled"]

    def preempt(i):
        nonlocal preemptions
        running.remove(i)
        waiting.insert(0, i)
        need[i] = state[i]["prompt"] + state[i]["generated"]
        state[i]["prefilled"] = 0
        preemptions += 1

    while now < horizon:
        while nxt < len(reqs) and reqs[nxt]["arrival"] <= now:
            waiting.append(reqs[nxt]["id"])
            nxt += 1
        if not waiting and not running:
            if nxt >= len(reqs):
                break
            now = reqs[nxt]["arrival"]
            continue
        used = sum(kv(i) for i in running)
        view = lambda i: dict(state[i], to_prefill=need[i] - state[i]["prefilled"])  # noqa: E731
        plan = scheduler.plan(now, [view(i) for i in waiting], [view(i) for i in running], used, KV_CAPACITY) or {}
        for i in list(plan.get("preempt") or []):
            if i in running:
                preempt(i)
        prefill = 0
        for i, n in dict(plan.get("prefill") or {}).items():
            if i not in state or (i not in waiting and i not in running) or state[i]["prefilled"] >= need[i]:
                continue
            n = min(int(n), need[i] - state[i]["prefilled"])
            if n <= 0:
                continue
            if i in waiting:
                waiting.remove(i)
                running.append(i)
            state[i]["prefilled"] += n
            prefill += n
        decoders = [i for i in running if state[i]["prefilled"] >= need[i]]
        while running and sum(kv(i) for i in running) + len(decoders) > KV_CAPACITY:
            preempt(running[-1])  # out of KV memory: the most recently admitted request is evicted
            decoders = [i for i in running if state[i]["prefilled"] >= need[i]]
        now += (STEP_MS + PREFILL_MS * prefill + DECODE_MS * len(decoders)) / 1000
        steps += 1
        for i in decoders:
            state[i]["generated"] += 1
            tokens[i].append(now)
            if state[i]["generated"] >= output[i]:
                running.remove(i)
    good, ttfts, gaps = 0, [], []
    for r in reqs:
        t = tokens[r["id"]]
        ttft = t[0] - r["arrival"] if t else math.inf
        gap = max((b - a for a, b in zip(t, t[1:])), default=0.0)
        ttfts.append(ttft)
        gaps.append(gap)
        if len(t) >= r["output"] and ttft <= TTFT_SLO_S and gap <= GAP_SLO_S:
            good += 1

    def p99(xs):
        xs = sorted(xs)
        value = xs[max(0, math.ceil(0.99 * len(xs)) - 1)]
        return None if math.isinf(value) else round(value * 1000, 1)

    return {"goodput": round(good / len(reqs), 4), "p99_ttft_ms": p99(ttfts), "p99_worst_gap_ms": p99(gaps),
            "preemptions": preemptions, "requests": len(reqs)}


class _Reference:
    BUDGET = 1024      # prefill tokens per step
    RESERVE = 0.15     # share of the KV cache kept free for decode growth

    def plan(self, now, waiting, running, kv_used, kv_capacity):
        prefill, budget = {}, self.BUDGET
        pending = 0
        for r in running:
            left = r["to_prefill"]
            if left > 0:
                pending += left
                if budget > 0:
                    n = min(budget, left)
                    prefill[r["id"]] = n
                    budget -= n
        free = kv_capacity * (1 - self.RESERVE) - kv_used - pending
        for r in waiting:
            if budget <= 0:
                break
            total = r["to_prefill"]
            if total > free:
                break
            n = min(budget, total)
            prefill[r["id"]] = n
            budget -= n
            free -= total
        return {"prefill": prefill}


def reference(seed, rate):
    return _simulate(_Reference(), seed, rate)


def call(module, args):
    if not hasattr(module, "Scheduler"):
        raise AttributeError("the solution does not define class Scheduler")
    return _simulate(module.Scheduler(), *args)


def compare(got, want, case):
    if got["goodput"] < TARGET:
        raise AssertionError(
            f"seed {case['seed']}, {case['rate']} requests/s: {got['goodput']:.1%} of requests met both SLOs "
            f"(first token within {TTFT_SLO_S:.0f} s, no gap between tokens over {GAP_SLO_S * 1000:.0f} ms); "
            f"the target is {TARGET:.0%}. Your run: {got}")


def functional_cases():
    return [{"_name": f"seed {seed}, {rate:g} req/s", "seed": seed, "rate": rate}
            for seed, rate in ((1, 9.0), (2, 9.0), (3, 9.0), (3, 10.0))]


def build():
    return Problem(
        slug="batch_scheduler",
        title="Schedule a continuous batch",
        difficulty="hard",
        summary="Write an LLM server's batch scheduler: chunked prefill and KV-cache admission that meet a TTFT and inter-token SLO.",
        params=["seed", "rate"],
        reference=reference,
        functional_cases=functional_cases,
        compare=compare,
        call=call,
        tags=["LLM serving", "continuous batching", "KV cache", "SLO"],
    )
