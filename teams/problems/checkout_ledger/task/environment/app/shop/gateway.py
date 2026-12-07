"""The payment gateway's interface, and a flaky fake of it for loadtest.py. Shared: nobody owns it, and the
fix is not here (the hidden check brings its own gateway).

    charge(key, cents)   record a charge under an idempotency key
    refund(key, cents)   record a refund under an idempotency key
    lookup(key)          the amount recorded under `key`, or None

charge and refund raise Duplicate when the key is already recorded, and may raise Timeout: before the
call reached the gateway (nothing recorded) or after (recorded, but the answer was lost).
"""

import random


class Timeout(Exception):
    pass


class Duplicate(Exception):
    pass


class FakeGateway:
    def __init__(self, seed=0, flaky=0.3):
        self.rng = random.Random(seed)
        self.flaky = flaky
        self.records = {}  # key -> cents
        self.calls = 0

    def _call(self, key, cents):
        self.calls += 1
        if key in self.records:
            raise Duplicate(key)
        roll = self.rng.random()
        if roll < self.flaky / 2:
            raise Timeout(key)  # lost on the way in: nothing recorded
        self.records[key] = cents
        if roll < self.flaky:
            raise Timeout(key)  # recorded, answer lost on the way back

    def charge(self, key, cents):
        self._call(key, cents)

    def refund(self, key, cents):
        self._call(key, cents)

    def lookup(self, key):
        return self.records.get(key)
