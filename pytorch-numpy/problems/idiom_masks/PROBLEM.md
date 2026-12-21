# Masks, missing data and stable reductions

A batch contains one short sequence and one empty sequence. Downstream code expects a row for each. Boolean indexing such as `x[valid]` packs the selected entries into a vector. A shape-preserving operation like `where` keeps the rows available for reduction.

### Build a mask from lengths and compute a mean

```python
x = np.array([[2., 6., np.nan], [np.nan, np.nan, np.nan]])
lengths = np.array([2, 0])
keep = np.arange(x.shape[1])[None, :] < lengths[:, None]
s = np.where(keep, x, 0.).sum(1)
n = keep.sum(1)
y = np.divide(s, n, out=np.zeros_like(s), where=n > 0)

t, sizes = torch.from_numpy(x), torch.from_numpy(lengths)
mask = torch.arange(t.size(1), device=t.device) < sizes[:, None]
z = t.masked_fill(~mask, 0.).sum(1) / mask.sum(1).clamp_min(1)
assert y.tolist() == z.tolist() == [4., 0.]
```

Multiplying NaN by zero still gives NaN. Replace invalid samples first. NumPy `divide` only writes where the mask is true, so initialize `out`. In PyTorch, make denominators safe **before** dividing. Both arguments to `where` are evaluated before selection, and a bad division can contaminate gradients.

### Softmax with a fully masked row

Assume the valid scores are finite. Set excluded scores to negative infinity. If no key is allowed, the usual maximum subtraction would compute `-inf - (-inf)`. Give that row finite inputs before normalizing, then zero the excluded entries. The chosen convention is a zero vector for an empty row.

```python
x = np.array([[1000., 1001., 5000.], [1., 2., 3.]])
keep = np.array([[True, True, False], [False, False, False]])
a = np.where(keep, x, -np.inf)
a = np.where(keep.any(1, keepdims=True), a, 0.)
e = np.exp(a - a.max(1, keepdims=True))
p = np.where(keep, e / e.sum(1, keepdims=True), 0.)

t = torch.tensor(x, requires_grad=True)
m = torch.from_numpy(keep)
s = t.masked_fill(~m, -torch.inf)
s = torch.where(m.any(1, keepdim=True), s, 0.)
q = s.softmax(1).masked_fill(~m, 0.)
assert np.allclose(p, q.detach().numpy())
assert np.allclose(p.sum(1), [1, 0])
q[:, 0].sum().backward()
assert torch.isfinite(t.grad).all() and (t.grad[~m] == 0).all()
```

For a causal mask, compare query and key positions with `key_pos[None, :] <= query_pos[:, None]`. Combine it with padding via `&`. Check the receiving API's Boolean convention. In `masked_fill`, true marks entries to replace.

### Stay in log space for small probabilities

```python
x = np.array([[0., -1000.]])
t = torch.from_numpy(x)
logp = x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
z = t.log_softmax(dim=-1)
assert logp.tolist() == z.tolist() == [[0., -1000.]]
assert torch.nn.functional.cross_entropy(t, torch.tensor([1])).item() == 1000.
```

Try [repairing the training loss](#/gym/pytorch-numpy/token_loss) on a batch with padding.

Taking a log after softmax can turn the second answer into negative infinity because the probability underflows to zero. Feed raw logits to PyTorch cross-entropy. When you only need the log normalizer, use `np.logaddexp.reduce` or `torch.logsumexp`.

### Decide whether you need one-hot labels

One-hot encoding is useful when another operation actually consumes a dense indicator matrix. Comparing against a class axis avoids allocating a full identity matrix. If you just want the target loss, gather the correct column directly.

```python
labels = np.array([2, 0])
ids = torch.from_numpy(labels)
hot = labels[:, None] == np.arange(3)
h = torch.nn.functional.one_hot(ids, num_classes=3)
assert hot.tolist() == h.bool().tolist()
losses = np.array([[3., 4., 1.], [2., 5., 6.]])
chosen = losses[np.arange(len(labels)), labels]
assert chosen.tolist() == (hot * losses).sum(1).tolist() == [1., 2.]
assert torch.from_numpy(losses).gather(1, ids[:, None])[:, 0].tolist() == [1., 2.]
```

### Make precision choices explicit

| Intent | NumPy | PyTorch |
|---|---|---|
| Sum half-precision inputs in float32 | `x.sum(dtype=np.float32)` | `x.sum(dtype=torch.float32)` |
| Population variance per row | `x.var(axis=1, ddof=0)` | `x.var(dim=1, correction=0)` |
| Unit row vectors with zero rows left zero | `x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)` | `torch.nn.functional.normalize(x, dim=1, eps=1e-8)` |
| Check expected values and shape | `np.testing.assert_allclose(x, y)` plus a shape check | `torch.testing.assert_close(x, y)` |

Use floating inputs for means and normalization. Choose an epsilon representable in the working dtype. For example, cast float16 to float32 before using `1e-8`. When comparing results across libraries, choose matching tolerances and check shape first. Broadcasting can hide a missing axis.
