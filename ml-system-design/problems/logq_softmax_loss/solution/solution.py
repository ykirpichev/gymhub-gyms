import numpy as np


def solve(
    user_emb: list[list[float]],
    item_emb: list[list[float]],
    item_prob: list[float],
    temperature: float,
) -> float:
    u = np.asarray(user_emb, dtype=float)
    v = np.asarray(item_emb, dtype=float)
    q = np.asarray(item_prob, dtype=float)
    logits = u @ v.T / temperature - np.log(q)[None, :]
    m = logits.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    return float(np.mean(lse - np.diag(logits)))
