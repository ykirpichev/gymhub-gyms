"""A deterministic toy language model: integer token weights from the context.

target(context) is the big model's weights over the vocabulary, draft(context) the small, cheaper one's
(it sees less context, so it is often, not always, right). Weights are non-negative ints; a weight of 0
means the token cannot come next. Every function here is pure: same context, same weights."""
from sim.vocab import V

_MASK = (1 << 64) - 1


def fnv(values):
    h = 0xCBF29CE484222325
    for value in values:
        for byte in int(value & 0xFFFFFFFF).to_bytes(4, "little"):
            h = ((h ^ byte) * 0x100000001B3) & _MASK
    return h


def _weights(key, spread):
    h = fnv(key)
    out = []
    for i in range(V):
        h = (h * 6364136223846793005 + 1442695040888963407) & _MASK
        w = (h >> 33) % spread
        out.append(0 if w < spread // 3 else w)
    if not any(out):
        out[key[-1] % V if key else 0] = 1
    return out


def target(context):
    return _weights(list(context[-3:]) + [len(context) % 7, 101], 12)


def draft(context):
    weights = _weights(list(context[-1:]) + [len(context) % 7, 101], 12)
    sharper = target(context)
    # The draft model agrees with the target on its favourite token most of the time.
    if len(context) % 5:
        best = max(range(V), key=lambda i: (sharper[i], -i))
        weights[best] += 12
    return weights


def sample(weights, u):
    """Inverse CDF: the first token whose cumulative weight exceeds u * total. u is (num, den)."""
    num, den = u
    total = sum(weights)
    acc = 0
    for token, w in enumerate(weights):
        acc += w
        if acc * den > num * total:
            return token
    raise ValueError("u must be below 1")
