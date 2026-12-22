# Train a histogram-boosted tree model

Write the core of LightGBM for binary classification: bin every feature once, then grow each tree from gradient and Hessian histograms.

`solve(X, y, X_test, rounds, depth, lr, lam, min_child, bins)` returns `(train_loss, test_prob)`.

- `X`: `N × D` floats, `y`: `N` labels in `{0, 1}` with both classes present, `X_test`: `M × D` floats.
- `train_loss`: `rounds + 1` floats, the mean binary cross-entropy on the training rows before the first tree and after each tree.
- `test_prob`: `M` floats, the final probability of class 1.

**Start.** Every row begins at the logit `F = log(p / (1 - p))`, where `p` is the mean of `y`.

**Bins.** The thresholds of feature `j` are fixed before the first tree:

```
edges[j] = np.unique(np.quantile(X[:, j], np.arange(1, bins) / bins))
```

A split `(j, e)` sends a row left when `x[j] <= edges[j][e]`.

**Trees.** With `p = sigmoid(F)`, each row has `g = p - y` and `h = p * (1 - p)`. Let `G` and `H` be their sums over a node. A node splits at the largest

```
gain = 0.5 * (GL² / (HL + lam) + GR² / (HR + lam) - G² / (H + lam))
```

over splits that leave at least one training row on each side and have `HL >= min_child` and `HR >= min_child`. Gains within `1e-9` of the best are ties: take the lowest feature, then the lowest edge. Do not split when the best gain is at most `1e-9`, or when the node is already `depth` splits below the root. A leaf's value is `-G / (H + lam)`, and each row's `F` grows by `lr` times the value of its leaf.

`lam > 0`, `depth >= 0`, `bins >= 2`.

```
solve([[1.], [2.], [3.], [4.]], [0, 0, 1, 1], [[0.], [9.]], 1, 1, 1.0, 1.0, 0.0, 4)
-> ([0.6931, 0.4144], [0.3392, 0.6608])
```

The edges are `[1.75, 2.5, 3.25]`. Splitting at 2.5 gives each leaf `|G| = 1` and `H = 0.5`, so the leaves are `∓1 / 1.5`.

One test has 60,000 rows, 8 features and 64 bins, and must finish in 10 seconds. Rescanning the rows for every threshold is too slow.

**Follow-ups** (answered in the worked solution)

- After splitting a node, which of the two child histograms can you get without touching any rows?
- How would you send missing values left or right?
- LightGBM grows the leaf with the best gain instead of a whole level. What changes?
