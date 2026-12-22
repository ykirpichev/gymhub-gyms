#### Approach

A threshold matters only through the rows it sends left, so replace each value by its bin code once. For a node, two weighted `bincount` calls per feature give the gradient and Hessian histograms, and their prefix sums give `GL` and `HL` for every edge. The node's rows are read once per feature however many thresholds there are.

`g` and `h` are computed at the start of the round and stay fixed while the tree grows. Adding each leaf's value to `F` as soon as the leaf is reached is safe, because nothing in the tree reads `F` again.

Test rows travel down the tree with the training rows. They never influence a split.

#### A solution

```python
import numpy as np
from numpy.typing import NDArray


Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def sigmoid(z: Floats) -> Floats:
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def best_split(
    codes: Ints, g: Floats, h: Floats, edges: list[Floats], lam: float, min_child: float
) -> tuple[int, int] | None:
    """Return (feature, edge) for the rows given, or None."""
    G, H = g.sum(), h.sum()
    gains = []
    for j, cuts in enumerate(edges):
        size = len(cuts) + 1
        count = np.cumsum(np.bincount(codes[:, j], minlength=size))[:-1]
        GL = np.cumsum(np.bincount(codes[:, j], weights=g, minlength=size))[:-1]
        HL = np.cumsum(np.bincount(codes[:, j], weights=h, minlength=size))[:-1]
        GR, HR = G - GL, H - HL
        legal = (count > 0) & (count < len(g)) & (HL >= min_child) & (HR >= min_child)
        gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - G**2 / (H + lam))
        gains.append(np.where(legal, gain, -np.inf))
    best = max(float(row.max()) for row in gains)
    if best <= 1e-9:
        return None
    for j, row in enumerate(gains):
        close = np.flatnonzero(row >= best - 1e-9)
        if len(close):
            return j, int(close[0])


def solve(
    X: list[list[float]],
    y: list[int],
    X_test: list[list[float]],
    rounds: int,
    depth: int,
    lr: float,
    lam: float,
    min_child: float,
    bins: int,
) -> tuple[list[float], list[float]]:
    x, t = np.asarray(X, float), np.asarray(y, float)
    q = np.asarray(X_test, float).reshape(-1, x.shape[1])
    edges = [np.unique(np.quantile(col, np.arange(1, bins) / bins)) for col in x.T]

    def encode(rows: Floats) -> Ints:
        return np.stack([np.searchsorted(e, col, side="left") for e, col in zip(edges, rows.T)], axis=1)

    codes, test_codes = encode(x), encode(q)
    base = np.log(t.mean() / (1 - t.mean()))
    F, F_test = np.full(len(x), base), np.full(len(q), base)

    def loss() -> float:
        return float(np.mean(np.logaddexp(0.0, F) - t * F))

    def grow(rows: Ints, test_rows: Ints, level: int) -> None:
        split = None
        if level < depth:
            split = best_split(codes[rows], g[rows], h[rows], edges, lam, min_child)
        if split is None:
            value = -g[rows].sum() / (h[rows].sum() + lam)
            F[rows] += lr * value
            F_test[test_rows] += lr * value
            return
        j, edge = split
        left, test_left = codes[rows, j] <= edge, test_codes[test_rows, j] <= edge
        grow(rows[left], test_rows[test_left], level + 1)
        grow(rows[~left], test_rows[~test_left], level + 1)

    losses = [loss()]
    for _ in range(rounds):
        p = sigmoid(F)
        g, h = p - t, p * (1 - p)
        grow(np.arange(len(x)), np.arange(len(q)), 0)
        losses.append(loss())
    return losses, sigmoid(F_test).tolist()
```

#### What it costs

Binning is `O(N log N)` per feature, once. A level costs `O(N · D + nodes · D · bins)`. Testing each threshold with its own mask costs `O(N · D · bins)`, 63 times more work here.

#### Pitfalls

- `side="right"` in `searchsorted` sends a value equal to an edge right instead of left.
- Refitting the edges on a node's rows, or on the test rows.
- Counting a side as non-empty from `HL > 0`. Use the row count: `h` underflows for very confident rows.
- Fitting the leaves to residual means. The Newton step divides by the Hessian plus `lam`.

#### Follow-up answers

- **Sibling histogram.** The larger child's is the parent's minus the smaller child's, so only the smaller child's rows are read. This roughly halves the work.
- **Missing values.** Give them their own bin. Evaluate every split twice, with that bin on the left and on the right, and store the better direction in the node.
- **Leaf-wise growth.** It lowers the training loss faster for the same number of leaves and makes deep, unbalanced trees. LightGBM therefore limits the number of leaves and the rows per leaf.
