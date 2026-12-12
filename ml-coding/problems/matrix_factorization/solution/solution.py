import numpy as np
from numpy.typing import NDArray


def solve(
    ratings: list[list[float]],
    P: list[list[float]],
    Q: list[list[float]],
    lr: float,
    lam: float,
    epochs: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    users = np.array(P, dtype=np.float64)
    items = np.array(Q, dtype=np.float64)
    if users.shape[1] != items.shape[1]:
        raise ValueError("P and Q must have the same rank")
    observations = [(int(u), int(i), r) for u, i, r in ratings]
    for _ in range(epochs):
        for u, i, r in observations:
            err = r - users[u] @ items[i]
            p_old = users[u].copy()
            users[u] += lr * (err * items[i] - lam * users[u])
            items[i] += lr * (err * p_old - lam * items[i])
    errors = [r - users[u] @ items[i] for u, i, r in observations]
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    return users, items, rmse
