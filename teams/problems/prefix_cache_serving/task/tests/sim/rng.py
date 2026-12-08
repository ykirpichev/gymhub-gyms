"""Seeded uniforms as exact fractions (num, den), keyed so a sequence's randomness depends only on the
seed, the sequence and the position, never on how the engine scheduled it."""
import random

DEN = 1 << 30


def uniform(*key):
    return random.Random(":".join(map(str, key))).randrange(DEN), DEN
