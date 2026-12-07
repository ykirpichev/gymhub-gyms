"""The verifier's payment gateway (driver.py installs it as shop.gateway, so the workspace's copy is never
used). Scripted (a list of outcomes, one per call) or seeded-flaky. Outcomes: "ok", "before" (Timeout,
nothing recorded), "after" (recorded, then Timeout)."""

import random


class Timeout(Exception):
    pass


class Duplicate(Exception):
    pass


class Gateway:
    def __init__(self, script=None, seed=None, flaky=0.0):
        self.script = list(script or [])
        self.rng = random.Random(seed)
        self.flaky = flaky
        self.records = {}
        self.calls = []

    def _outcome(self):
        if self.script:
            return self.script.pop(0)
        roll = self.rng.random()
        return "before" if roll < self.flaky / 2 else "after" if roll < self.flaky else "ok"

    def _call(self, kind, key, cents):
        self.calls.append([kind, key, cents])
        if key in self.records:
            raise Duplicate(key)
        outcome = self._outcome()
        if outcome == "before":
            raise Timeout(key)
        self.records[key] = cents
        if outcome == "after":
            raise Timeout(key)

    def charge(self, key, cents):
        self._call("charge", key, cents)

    def refund(self, key, cents):
        self._call("refund", key, cents)

    def lookup(self, key):
        return self.records.get(key)
