#### The idea
Only the observed ratings enter the loss, `Σ (r − pᵤ·qᵢ)² + λ(‖pᵤ‖² + ‖qᵢ‖²)`. SGD takes one triple at a time; the
gradient of that triple's term touches only `P[u]` and `Q[i]`. The one trap is the order of the two updates: both use
the factors from **before** this triple, so save `p` before overwriting `P[u]`.

#### A solution
```python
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
```

`np.array(P, ...)` copies, so the caller's lists are never modified.

#### What it costs
Each epoch is `O(|ratings|·k)`, independent of the full `n_users × n_items` matrix, which is the point: rating
matrices are 99% empty. The alternative is ALS (alternating least squares): fix `Q`, solve a small ridge regression for
every user in closed form, then swap. ALS parallelises well and handles implicit feedback (Spark's recommender uses
it); SGD is simpler and works for any differentiable loss.

#### Pitfalls
- Updating `Q[i]` with the new `P[u]`.
- Treating missing entries as zero ratings, which teaches the model that every user dislikes everything they have not
  seen.
- Computing the RMSE over the whole matrix.
- Modifying `P` and `Q` in place when the caller passed arrays.

#### Follow-up answers

- **How do you recommend for a brand-new user with no ratings?** There is no factor to use. Start with popular items or a model on user attributes, and ask for a few ratings. With the item factors fixed, a user's vector is then a small least-squares problem.
- **How would you handle implicit feedback (clicks) instead of explicit ratings?** A missing click is not a dislike. Weight observed pairs strongly and unobserved ones weakly, or train on sampled negatives with a ranking loss such as BPR.
- **How does alternating least squares differ from this gradient update?** ALS fixes the item factors and solves exactly for each user, then the reverse. It has no learning rate, every user can be solved in parallel, and it suits implicit data where all cells have a weight. SGD is simpler and handles other losses.
