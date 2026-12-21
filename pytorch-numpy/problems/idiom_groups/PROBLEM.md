# Weights, sparse keys and segments

Compute sums and means for three values grouped under two sparse IDs, 8 and 900,000,000. Indexing a dense histogram by the original ID would allocate almost a billion bins.

### Compress the keys and keep the dictionary

```python
user = np.array([900000000, 8, 900000000])
amount = np.array([5., 7., 4.])
keys, group, n = np.unique(user, return_inverse=True, return_counts=True)
total = np.bincount(group, weights=amount)
assert np.array_equal(keys[group], user)
assert keys.tolist() == [8, 900000000]
assert (total / n).tolist() == [7., 4.5]

u, v = torch.from_numpy(user), torch.from_numpy(amount)
key, g, count = torch.unique(u, sorted=True, return_inverse=True, return_counts=True)
s = v.new_zeros(key.numel()).index_add_(0, g, v)
assert torch.equal(key[g], u)
assert (s / count).tolist() == [7., 4.5]
```

`group` assigns a dense index to each input. `keys` maps the indices back to the original IDs. To assign the mean of each group to its inputs, gather `(total / n)[group]`. For multi-column keys use `np.unique(pairs, axis=0, return_inverse=True)` or `torch.unique(pairs, dim=0, return_inverse=True)`. When equal IDs are already adjacent, `torch.unique_consecutive` can identify runs without sorting.

### Accumulate whole feature vectors

Here the output must include a row for every known group, even absent ones. Define an absent group's mean as zero. Dividing by at least one implements that rule because the empty sum is zero.

```python
g = np.array([1, 0, 1])
x = np.array([[2., 6.], [8., 2.], [4., 0.]])
s = np.zeros((3, 2), dtype=x.dtype)
np.add.at(s, g, x)
n = np.bincount(g, minlength=3)[:, None]
y = s / np.maximum(n, 1)

i, t = torch.from_numpy(g), torch.from_numpy(x)
a = t.new_zeros((3, 2)).index_add_(0, i, t)
b = torch.bincount(i, minlength=3)[:, None]
z = a / b.clamp_min(1)
assert y.tolist() == z.tolist() == [[8, 2], [3, 3], [0, 0]]
```

`s[g] += x` in NumPy gathers into a temporary and can lose repeated updates. `np.add.at` handles each occurrence. PyTorch `index_add_` uses one ID per slice. `scatter_add_` lets each element choose a destination. For trainable weights, scatter into a fresh floating destination with source and index of matching shape so gradients can flow to the source values.

### Change the reduction

```python
g, v = np.array([1, 0, 1]), np.array([-4., 2., -1.])
best = np.full(3, -np.inf)
np.maximum.at(best, g, v)
t, i = torch.from_numpy(v), torch.from_numpy(g)
z = t.new_full((3,), -torch.inf)
z.scatter_reduce_(0, i, t, reduce="amax", include_self=True)
assert best.tolist() == z.tolist() == [2., -1., -np.inf]
```

Zero initialization would beat every negative score. Use the identity of the reduction, then decide separately how an empty group should appear to callers. For sorted groups, NumPy can also reduce contiguous runs with `np.add.reduceat(values, starts)` where `starts` contains the first index of each nonempty run.
