# Shapes, axes and views

A sensor sends one trace per row. Center each trace, then apply one gain per sensor. Write the intended shapes first. A mean of shape `(B, 1)` varies across sensors and stays fixed across time.

```python
x = np.array([[1., 3., 5.], [4., 4., 7.]])
gain = np.array([2., 3.])
y = (x - x.mean(axis=1, keepdims=True)) * gain[:, None]
t, g = torch.from_numpy(x), torch.from_numpy(gain)
z = (t - t.mean(dim=1, keepdim=True)) * g.unsqueeze(1)
assert y.tolist() == z.tolist() == [[-4, 0, 4], [-3, -3, 6]]
```

Try dropping `[:, None]`. On this rectangular matrix the sizes disagree. On a square matrix the same mistake silently scales columns. Use unequal sizes when testing axes, then test a batch of one.

### A small translation table

Assume `x` has shape `(B, T)`, `v` has shape `(T,)` and `a` has shape `(B, H, T, D)`. In each column the inputs belong to that library.

| Intent | NumPy | PyTorch |
|---|---|---|
| Keep a column axis | `x[:, :1]` | `x[:, :1]` |
| Remove just that axis | `x[:, :1].squeeze(axis=1)` | `x[:, :1].squeeze(1)` |
| Combine batches into (2B, T) | `np.concatenate([x, x])` | `torch.cat([x, x])` |
| Introduce a pair axis (B, 2, T) | `np.stack([x, x], axis=1)` | `torch.stack([x, x], dim=1)` |
| Read one vector as B rows | `np.broadcast_to(v, (B, T))` | `v.expand(B, T)` |
| Copy each element twice | `np.repeat(v, 2)` | `v.repeat_interleave(2)` |
| Copy the whole vector twice | `np.tile(v, 2)` | `v.repeat(2)` |
| Move heads behind time | `np.moveaxis(a, 1, 2)` | `a.movedim(1, 2)` |
| Reduce time and features | `a.sum(axis=(-2, -1))` | `a.sum(dim=(-2, -1))` |
| Allocate matching zeros | `np.zeros_like(x)` | `torch.zeros_like(x)` |

### Move the axes before merging them

To join attention heads, the desired row for time 0 contains the features of **every** head at time 0. A bare reshape reads through time first.

```python
a = np.arange(12).reshape(1, 2, 3, 2)  # B, H, T, D
t = torch.from_numpy(a)
y = a.transpose(0, 2, 1, 3).reshape(1, 3, 4)
z = t.permute(0, 2, 1, 3).reshape(1, 3, 4)
assert y.tolist() == z.tolist()
assert y[0, 0].tolist() == [0, 1, 6, 7]
assert a.reshape(1, 3, 4)[0, 0].tolist() == [0, 1, 2, 3]
```

Basic slicing and axis swaps usually share storage. Advanced integer indexing gathers a copy. NumPy strides count bytes, PyTorch strides count elements. A broadcast axis can have stride zero, so many coordinates refer to a single value. Use `.copy()` or `.clone()` before independent edits.

PyTorch `view` needs compatible strides. `reshape` may copy to get the requested layout. Use `contiguous()` when a downstream operation requires it. A cheap view can still feed an expensive computation.

### Build a coordinate grid without repeating the coordinates

For a radial mask, keep row coordinates in a column and column coordinates in a row. Only the result needs a full grid. This pattern also produces triangular masks and pairwise time differences.

```python
r, c = np.ogrid[-1:2, -2:3]
disk = r*r + c*c <= 1
i, j = torch.arange(-1, 2)[:, None], torch.arange(-2, 3)[None, :]
mask = i*i + j*j <= 1
assert disk.shape == (3, 5) and disk.sum() == 5
assert disk.tolist() == mask.tolist()
```

When a function needs both full coordinate arrays, use `np.meshgrid` or `torch.meshgrid` with `indexing="ij"` to keep the first input on the first axis.
