# Gather, sort and search

Each query has its own shortlist. For two rows and two selected columns per row, the output should have shape `(2, 2)`. The index matrix is a map from each output position to a source column.

```python
x = np.array([[7, 9, 9, 2], [4, 2, 8, 6]])
t = torch.from_numpy(x)
i = np.array([[1, 2], [2, 3]])
y = np.take_along_axis(x, i, axis=1)
z = t.gather(1, torch.from_numpy(i))
assert y.tolist() == z.tolist() == [[9, 9], [8, 6]]

# Two coordinates versus every combination of those rows and columns
r, c = np.array([0, 1]), np.array([1, 3])
assert x[r, c].tolist() == [9, 6]
assert x[np.ix_(r, c)].tolist() == [[9, 2], [2, 6]]
assert t[[0, 1], [1, 3]].tolist() == [9, 6]
assert t[torch.arange(2)[:, None], [1, 3]].tolist() == [[9, 2], [2, 6]]
```

For a payload `(B, N, D)` and IDs `(B, K)`, add the feature axis to the IDs. NumPy can broadcast it in `take_along_axis`. PyTorch `gather` uses the exact index shape, so use `ids[..., None].expand(-1, -1, D)`.

### Select a set or define an order

When only membership matters, partition the scores. For `1 <= k <= N`, the final k positions contain the largest k scores in unspecified order. Keep the indices to fetch the corresponding payloads.

```python
x = np.array([[3., 8., 1., 5.], [7., 2., 6., 4.]])
t, k = torch.from_numpy(x), 2
i = np.argpartition(x, -k, axis=1)[:, -k:]
y = np.take_along_axis(x, i, axis=1)
values, ids = t.topk(k, dim=1)
assert np.sort(y, axis=1).tolist() == values.flip(1).tolist()
assert torch.equal(t.gather(1, ids), values)
```

If a tie crosses the cutoff, `topk` and partition can pick different winners. For a specific rule such as “earlier column wins”, use a stable descending sort. Reversing an ascending order also reverses ties. Negating the NumPy scores below assumes finite floats. Unsigned integers can wrap.

```python
x = np.array([7., 9., 9., 2.])
order = np.argsort(-x, kind="stable")
p = torch.from_numpy(x).argsort(descending=True, stable=True)
assert order.tolist() == p.tolist() == [1, 2, 0, 3]

# Invert a permutation in linear work. Each destination occurs once.
rank = np.empty_like(order)
rank[order] = np.arange(order.size)
r = torch.empty_like(p)
r.scatter_(0, p, torch.arange(p.numel(), device=p.device))
assert rank.tolist() == r.tolist() == [2, 0, 1, 3]
```

`order[position]` gives an original ID. `rank[id]` gives its zero-based position. Sorting the permutation again with `argsort` also inverts it. The assignment above is safe because a permutation has no repeats.

### Bin continuous values with sorted boundaries

```python
edges, x = np.array([10, 20]), np.array([5, 10, 19, 20])
i = np.searchsorted(edges, x, side="right")
j = torch.bucketize(torch.from_numpy(x), torch.from_numpy(edges), right=True)
assert i.tolist() == j.tolist() == [0, 1, 1, 2]
```

Here equality goes into the upper bin. For an exact lookup in a sorted table, check both the insertion position and equality. A position equal to the length is a valid insertion point and an invalid read.

### Find the first match, including no match

On a nonempty axis, the first maximum of a Boolean row is its first true position **if one exists**. An all-false row also returns index zero. Pair the index with an existence test. For the last match, reverse the axis, find the first match and subtract its position from the width minus one.

```python
m = np.array([[False, True, True], [False, False, False], [True, False, True]])
t = torch.from_numpy(m)
first = np.where(m.any(1), m.argmax(1), -1)
pos = torch.where(t.any(1), t.long().argmax(1), -1)
assert first.tolist() == pos.tolist() == [1, -1, 0]
```

Treat −1 as a sentinel. Using it directly in Python indexing would select the last element.
