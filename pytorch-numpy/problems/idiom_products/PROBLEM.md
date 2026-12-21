# Pairwise distances, attention and linear systems

A retrieval system compares N queries to M documents with D features each. Start by writing the slowest dimension on paper. If the output has shape `(N, M)`, where did D go?

### Give the two sets separate axes

```python
x = np.array([[0., 0.], [2., 1.]])
y = np.array([[1., 1.], [3., 1.], [0., 0.]])
a, b = torch.from_numpy(x), torch.from_numpy(y)
direct = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
assert direct.tolist() == [[2, 10, 0], [1, 1, 5]]
assert np.allclose(direct, torch.cdist(a, b).square().numpy())
```

The difference has shape `(N, M, D)`. For a large D, expand the square instead. Each norm vector broadcasts along the other set's axis. The cross term is a matrix multiply. This version only needs pairwise intermediates of shape `(N, M)`.

```python
x = np.array([[0., 0.], [2., 1.]])
y = np.array([[1., 1.], [3., 1.], [0., 0.]])
a, b = torch.from_numpy(x), torch.from_numpy(y)
d = (x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2 * (x @ y.T)
z = a.square().sum(1)[:, None] + b.square().sum(1) - 2 * (a @ b.T)
assert np.maximum(d, 0).tolist() == z.clamp_min(0).tolist() == [[2, 10, 0], [1, 1, 5]]
```

Roundoff can give a tiny negative squared distance. Clamping fixes the sign, but cannot restore precision lost by subtracting similar large numbers. For near neighbors, recompute finalists by direct differences. If even the score matrix is too large, process documents in blocks and merge each block's best k with the running best k.

### Read a contraction from the output

For attention, each head pairs every query q with every key k and sums the feature products d. Keep batch b and head h aligned. The labels after the arrow spell out the result.

```python
q = np.arange(12.).reshape(1, 2, 3, 2)
k = np.arange(16.).reshape(1, 2, 4, 2)
a, b = torch.from_numpy(q), torch.from_numpy(k)
scores = np.einsum("bhqd,bhkd->bhqk", q, k)
z = a @ b.transpose(-1, -2)
assert scores.shape == (1, 2, 3, 4)
assert np.array_equal(scores, q @ k.swapaxes(-1, -2))
assert torch.equal(z, torch.einsum("bhqd,bhkd->bhqk", a, b))
assert np.array_equal(scores, z.numpy())
```

For scaled dot-product attention, divide by the square root of the head width, normalize over keys, then multiply by values. Transpose only the last two axes. On a higher-rank NumPy array `.T` reverses all axes.

| Intent | Equation for `np.einsum` or `torch.einsum` |
|---|---|
| One dot product per example | `"bd,bd->b"` |
| One outer product per example | `"bi,bj->bij"` |
| Diagonal over the final two axes | `"...ii->...i"` |
| Trace of each square matrix | `"...ii->..."` |
| One weighted average per batch for normalized weights | `"bt,btd->bd"` |

### Solve a system directly

For a nonsingular square matrix A and a right-hand side b, solve `A @ x = b`. Computing and storing the whole inverse to apply it once adds unnecessary work. Use a residual as a check.

```python
A = np.array([[3., 1.], [1., 2.]])
b = np.array([7., 4.])
x = np.linalg.solve(A, b)
t, rhs = torch.from_numpy(A), torch.from_numpy(b)
z = torch.linalg.solve(t, rhs)
assert np.allclose(A @ x, b) and torch.allclose(t @ z, rhs)
assert np.allclose(x, [2, 1]) and np.allclose(x, z.numpy())
```

For a rectangular least-squares problem, use `np.linalg.lstsq(A, b, rcond=None)[0]` or `torch.linalg.lstsq(A, b).solution`. Forming `A.T @ A` can magnify conditioning problems.
