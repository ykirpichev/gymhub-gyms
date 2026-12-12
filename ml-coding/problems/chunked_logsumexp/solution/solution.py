import numpy as np


def solve(chunks: list[list[float]]) -> float:
    """Return a single natural-log normalizer for all nonempty chunks."""
    total = -np.inf
    for chunk in chunks:
        if not chunk:
            continue
        scores = np.asarray(chunk, dtype=np.float64)
        peak = scores.max()
        local = peak + np.log(np.exp(scores - peak).sum())
        total = np.logaddexp(total, local)
    return float(total)
