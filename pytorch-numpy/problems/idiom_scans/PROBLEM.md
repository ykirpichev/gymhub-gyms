# Windows, intervals and prefix sums

The last three samples of a signal determine a rolling statistic. If you need the samples themselves, expose a window axis. If you only need their sum, two prefix values suffice.

### Expose the neighborhood

```python
x = np.array([2., 5., 1., 3., 8.])
t = torch.from_numpy(x)
w = np.lib.stride_tricks.sliding_window_view(x, 3)
v = t.unfold(0, 3, 1)   # axis, width, step
assert w.tolist() == v.tolist() == [[2, 5, 1], [5, 1, 3], [1, 3, 8]]
assert w.max(axis=-1).tolist() == v.amax(dim=-1).tolist() == [5, 5, 8]
```

A 1-D input of length N gives `(N - W + 1, W)` at stride one. Neighboring windows share elements. Treat them as read-only. A view is cheap to create, yet a naive sum still visits W entries per window. For images, apply `sliding_window_view(image, (h, w), axis=(-2, -1))` or `image.unfold(-2, h, 1).unfold(-2, w, 1)`. After the first unfold the patch height occupies the last axis.

### Sum a half-open range with two reads

Let `p[i]` sum the first i samples. Then `p[0] = 0` and `sum(x[l:r]) = p[r] - p[l]`, including when l equals r. Slide both endpoints together for a rolling sum.

```python
x = np.array([2., 5., 1., 3., 8.])
t = torch.from_numpy(x)
p = np.r_[0., np.cumsum(x)]
q = torch.cat([t.new_zeros(1), t.cumsum(0)])
assert p.tolist() == q.tolist() == [0, 2, 7, 8, 11, 19]
assert (p[3:] - p[:-3]).tolist() == (q[3:] - q[:-3]).tolist() == [8, 9, 12]
```

A prefix costs O(N) once, then each interval costs O(1). Choose an accumulator wide enough for the full sum. Subtracting two large, nearly equal floating prefixes can erase a small interval.

### Reverse the problem with a difference array

Add 2 over `[0, 3)` and 5 over `[1, 3)`. Record just the changes at the endpoints, then integrate once. Several intervals can end at the same position.

```python
idx, delta = np.array([0, 1, 3, 3]), np.array([2, 5, -2, -5])
d = np.zeros(5, dtype=np.int64)  # four positions plus an end sentinel
np.add.at(d, idx, delta)
t = torch.zeros(5, dtype=torch.long)
t.index_add_(0, torch.from_numpy(idx), torch.from_numpy(delta))
assert d.cumsum()[:-1].tolist() == t.cumsum(0)[:-1].tolist() == [2, 7, 7, 0]
```

### Turn lengths into row IDs or offsets

For lengths `[2, 0, 3]` the concatenated values belong to rows `[0, 0, 2, 2, 2]`. Boundaries are `[0, 2, 2, 5]`. Repeated boundaries encode empty rows without any padding.

```python
lengths = np.array([2, 0, 3])
n = torch.from_numpy(lengths)
rows = np.repeat(np.arange(len(lengths)), lengths)
ids = torch.arange(len(n), device=n.device).repeat_interleave(n)
assert rows.tolist() == ids.tolist() == [0, 0, 2, 2, 2]
assert np.r_[0, lengths.cumsum()].tolist() == [0, 2, 2, 5]
```

Use row IDs to scatter unsorted contributions. Use boundaries when values are already grouped. Another useful scan is run-length encoding. Compare adjacent entries, mark the first element of every run, and cumulatively sum those flags to obtain run IDs. For `[4, 4, 2, 4]` the zero-based IDs are `[0, 0, 1, 2]`. The last 4 starts a new run.

### Forward-fill by scanning positions

The most recent measurement can be smaller than an earlier one. A running maximum of the **values** would keep the wrong measurement. Instead, carry the largest valid **position** seen so far and gather once. Keep leading gaps missing.

```python
x = np.array([np.nan, 8., np.nan, 3., np.nan])
i = np.where(np.isnan(x), 0, np.arange(len(x)))
y = x[np.maximum.accumulate(i)]
t = torch.from_numpy(x)
j = torch.where(t.isnan(), 0, torch.arange(len(t), device=t.device))
z = t[j.cummax(0).values]
assert np.allclose(y, [np.nan, 8., 8., 3., 3.], equal_nan=True)
assert np.allclose(y, z.numpy(), equal_nan=True)
```
