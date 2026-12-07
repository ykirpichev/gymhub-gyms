"""Runs as uid 65534: the only process that imports the participant's code. Runs one scenario (argv[1])
and prints one JSON line of observations."""
import json
import sys
import threading
import time

sys.path.insert(0, "/app")
from weights import LoadingCache  # noqa: E402


class Loader:
    def __init__(self, delay, fail_first=(), returns=None):
        self.delay, self.fail_first, self.returns = delay, set(fail_first), returns
        self.calls, self.lock = {}, threading.Lock()

    def __call__(self, key):
        with self.lock:
            self.calls[key] = self.calls.get(key, 0) + 1
            n = self.calls[key]
        time.sleep(self.delay)
        if key in self.fail_first and n == 1:
            raise ValueError(f"cannot load {key}")
        return self.returns if self.returns is not None or key == "none" else {"key": key, "n": n}


def threads(n, fn):
    out = [None] * n
    def run(i):
        try:
            out[i] = ("ok", fn(i))
        except Exception as exc:  # noqa: BLE001
            out[i] = ("err", exc)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    return out


def stampede():
    loader = Loader(0.3)
    cache = LoadingCache(loader)
    out = threads(32, lambda i: cache.get("adapter"))
    vals = [v for k, v in out if k == "ok"]
    return {"calls": loader.calls.get("adapter", 0), "ok": len(vals),
            "same_object": len(vals) == 32 and all(v is vals[0] for v in vals)}


def parallel_keys():
    loader = Loader(0.4)
    cache = LoadingCache(loader)
    t0 = time.monotonic()
    out = threads(8, lambda i: cache.get(f"k{i}"))
    return {"elapsed": time.monotonic() - t0, "ok": sum(k == "ok" for k, _ in out),
            "right": all(k == "ok" and v["key"] == f"k{i}" for i, (k, v) in enumerate(out))}


def hit_during_load():
    loader = Loader(1.0)
    cache = LoadingCache(loader)
    loader.delay = 0.0
    cache.get("warm")
    loader.delay = 1.0
    cold = threading.Thread(target=cache.get, args=("cold",))
    cold.start()
    time.sleep(0.15)
    t0 = time.monotonic()
    value = cache.get("warm")
    elapsed = time.monotonic() - t0
    cold.join(5)
    return {"elapsed": elapsed, "right": value["key"] == "warm", "calls": loader.calls}


def failure():
    loader = Loader(0.3, fail_first={"bad"})
    cache = LoadingCache(loader)
    out = threads(8, lambda i: cache.get("bad"))
    errs = [v for k, v in out if k == "err"]
    first = {"errors": len(errs), "value_errors": sum(isinstance(e, ValueError) and "cannot load bad" in str(e) for e in errs),
             "calls": loader.calls.get("bad", 0)}
    try:
        again = cache.get("bad")
        retry = {"ok": again == {"key": "bad", "n": 2}, "calls": loader.calls.get("bad", 0)}
    except Exception as exc:  # noqa: BLE001
        retry = {"ok": False, "raised": type(exc).__name__, "calls": loader.calls.get("bad", 0)}
    return {"first": first, "retry": retry}


def many_keys():
    loader = Loader(0.02)
    cache = LoadingCache(loader)
    out = threads(200, lambda i: cache.get(f"m{i % 20}"))
    return {"calls": sorted(loader.calls.values()) == [1] * 20,
            "right": all(k == "ok" and v["key"] == f"m{i % 20}" for i, (k, v) in enumerate(out))}


def none_value():
    loader = Loader(0.05)
    cache = LoadingCache(loader)
    a = threads(4, lambda i: cache.get("none"))
    b = cache.get("none")
    return {"calls": loader.calls.get("none", 0), "right": b is None and all(k == "ok" and v is None for k, v in a)}


def nested():
    base = Loader(0.2)
    cache = None

    def loader(key):
        if key.startswith("adapter"):
            return {"adapter": key, "base": cache.get("base")}
        return base(key)
    cache = LoadingCache(loader)
    out = threads(6, lambda i: cache.get(f"adapter{i % 3}"))
    return {"right": all(k == "ok" and v["base"] is out[0][1]["base"] for k, v in out), "base_calls": base.calls.get("base", 0)}


print(json.dumps(globals()[sys.argv[1]]()), flush=True)
