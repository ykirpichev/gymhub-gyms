"""Runs as uid 65534: the only process that imports the participant's code. Reads one scenario (JSON on
stdin, made by harness.py), runs every call through call_with_retries against a scripted gateway, fake
clock and recorded random source, and prints one JSON line: what happened, call by call."""
import copy
import json
import random
import sys

sys.path.insert(0, "/app")
from inference_client import retry  # noqa: E402

scenario = json.loads(sys.stdin.read())


class Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t


class Budget:  # the contract's budget, the verifier's own copy
    def __init__(self, ratio=0.1, reserve=10.0):
        self.ratio, self.cap, self.tokens = ratio, reserve, reserve

    def deposit(self):
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def try_spend(self):
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class Rng:
    def __init__(self, seed, events):
        self._r, self._events = random.Random(seed), events

    def uniform(self, a, b):
        value = self._r.uniform(a, b)
        self._events.append(["rng", round(a, 9), round(b, 9)])
        return value


ERRORS = {"ConnectionError": ConnectionError, "TimeoutError": TimeoutError, "ValueError": ValueError}
clock, budget = Clock(), Budget()
policy = retry.Policy(**scenario["policy"])
trace = []
for call in scenario["calls"]:
    events = []
    rng = Rng(call["seed"], events)
    outcomes = call["outcomes"]
    request = {"method": call["method"], "path": "/v1/completions", "headers": dict(call["headers"])}
    before = copy.deepcopy(request)
    sends = [0]

    def send(req, outcomes=outcomes, events=events, sends=sends):
        out = outcomes[min(sends[0], len(outcomes) - 1)]
        sends[0] += 1
        events.append(["send", req == before])
        clock.t += out["latency"]
        if out["kind"] == "error":
            raise ERRORS[out["error"]]("scripted")
        return retry.Response(out["status"], dict(out.get("headers") or {}))

    def sleep(seconds, events=events):
        events.append(["sleep", round(float(seconds), 9)])
        clock.t += float(seconds)

    try:
        result = retry.call_with_retries(send, request, budget=budget, sleep=sleep, now=clock.now, rng=rng, policy=policy)
        events.append(["return", getattr(result, "status", repr(result))])
    except Exception as exc:  # noqa: BLE001
        events.append(["raise", type(exc).__name__])
    events.append(["unchanged", request == before])
    trace.append(events)
print(json.dumps({"trace": trace}), flush=True)
