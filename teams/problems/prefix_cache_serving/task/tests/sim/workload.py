"""Seeded traffic: requests that share system prompts (so the prefix cache matters), two tiers, some
asking for two samples (so blocks are shared and copied on write), stop strings and length limits."""
import random

from sim.vocab import V

CONFIGS = {
    "roomy": {"block_size": 4, "n_blocks": 96, "max_running": 8, "draft_k": 3, "starve_after": 30, "rescue_after": 4},
    "tight": {"block_size": 4, "n_blocks": 34, "max_running": 6, "draft_k": 3, "starve_after": 25, "rescue_after": 3},
    "wide": {"block_size": 8, "n_blocks": 22, "max_running": 5, "draft_k": 4, "starve_after": 20, "rescue_after": 5},
}
STOPS = ["END", "\n\n", "</s>", "é!", "→?"]


def requests(seed, count=28):
    rng = random.Random(f"workload:{seed}")
    systems = [[rng.randrange(V) for _ in range(rng.choice((8, 9, 12, 16)))] for _ in range(3)]
    out, t = [], 0
    for rid in range(count):
        t += rng.choice((0, 0, 1, 1, 2, 3, 5))
        prompt = (rng.choice(systems) if rng.random() < 0.75 else []) + [rng.randrange(V) for _ in range(rng.randrange(1, 14))]
        out.append({
            "id": rid,
            "tier": "interactive" if rng.random() < 0.4 else "batch",
            "arrival": t,
            "prompt": prompt,
            "n": 2 if rng.random() < 0.25 else 1,
            "max_new": rng.randrange(6, 36),
            "stops": rng.sample(STOPS, rng.randrange(0, 3)),
        })
    return out
