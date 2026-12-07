"""How long dedupe takes on a corpus-shaped input: python3 bench.py [unique lines, default 10000]"""
import random
import sys
import time

from textkit.dedupe import dedupe

rng = random.Random(0)
words = [f"tok{i}" for i in range(5000)]
lines = [" ".join(rng.choice(words) for _ in range(8)) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)]
lines += [line.upper() for line in rng.sample(lines, len(lines))]
rng.shuffle(lines)
start = time.perf_counter()
kept = dedupe(lines)
print(f"{len(lines)} lines -> {len(kept)} kept in {time.perf_counter() - start:.3f} s")
