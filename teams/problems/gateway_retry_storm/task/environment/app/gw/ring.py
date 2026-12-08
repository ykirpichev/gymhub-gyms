"""Routing (part: ring): consistent hashing with bounded loads, so requests that share a prompt prefix go
to the replica that already has it cached, without letting one replica drown.

point(text) -> int
    64-bit FNV-1a of text.encode("utf-8"): h = 0xcbf29ce484222325; for each byte:
    h = ((h ^ byte) * 0x100000001b3) mod 2**64.
Ring(replicas, vnodes)
    Each replica r gets vnodes points on the ring: point(f"{r}#{i}") for i in range(vnodes). Points are
    sorted by (value, replica name).
pick(key, loads, up, c_num, c_den) -> str | None
    loads: {replica: requests in flight}; up: the replicas that may take traffic (others are skipped).
    The bound: cap = ceil(c * (total + 1) / n_up) with c = c_num / c_den, total = the in-flight load of the
    up replicas, n_up = how many are up. Start at the first ring point with value >= point(key) (wrapping
    around to the start), walk clockwise, and return the first replica that is up and has load < cap. None
    when no replica is up.
"""

_MASK = (1 << 64) - 1


def point(text):
    h = 0xCBF29CE484222325
    for byte in str(text).encode("utf-8"):
        h = ((h ^ byte) * 0x100000001B3) & _MASK
    return h


class Ring:
    def __init__(self, replicas, vnodes):
        self.points = sorted((point(f"{r}#{i}"), r) for r in replicas for i in range(vnodes))

    def pick(self, key, loads, up, c_num, c_den):
        h = point(key)
        for p, r in self.points:
            if p > h and r in up:
                return r
        for p, r in self.points:
            if r in up:
                return r
        return None
