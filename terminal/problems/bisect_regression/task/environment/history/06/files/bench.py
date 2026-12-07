"""How long dedupe takes on a corpus-shaped input: python3 bench.py"""
import random
import time

from textkit.dedupe import dedupe

rng = random.Random(0)
words = [f"tok{i}" for i in range(5000)]
lines = [" ".join(rng.choice(words) for _ in range(8)) for _ in range(10000)]
lines += [line.upper() for line in rng.sample(lines, 10000)]
rng.shuffle(lines)
start = time.perf_counter()
kept = dedupe(lines)
print(f"{len(lines)} lines -> {len(kept)} kept in {time.perf_counter() - start:.3f} s")
