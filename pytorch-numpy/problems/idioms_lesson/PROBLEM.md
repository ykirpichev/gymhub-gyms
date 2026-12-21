# The offset trick for batched counting

Three people vote on each of two photos. Labels are integers from 0 to 3. A single histogram of all six votes loses the photo. How can one call to `bincount` keep the photos separate?

| Photo | Votes | Add to every vote | Flat bin IDs | Counts for classes 0, 1, 2, 3 |
|---|---|---|---|---|
| 0 | 2, 0, 2 | 0 | 2, 0, 2 | 1, 0, 2, 0 |
| 1 | 1, 1, 0 | 4 | 5, 5, 4 | 1, 2, 0, 0 |

**Give each row its own block of K bins.** The flat position of cell `(row, label)` in a row-major table is `row * K + label`. Integer division by K recovers the row. The remainder recovers the label. Equal labels in different rows can no longer collide.

### NumPy and PyTorch on the same votes

Each Python block in this chapter runs independently after `import numpy as np` and `import torch`. Try changing one vote and predicting the two cells that change.

```python
a = np.array([[2, 0, 2], [1, 1, 0]], dtype=np.int64)
B, K = len(a), 4
offset = np.arange(B)[:, None] * K          # (B, 1)
keys = (a + offset).ravel()                 # (B*N,)
counts = np.bincount(keys, minlength=B*K).reshape(B, K)
assert counts.tolist() == [[1, 0, 2, 0], [1, 2, 0, 0]]
assert np.all(counts.sum(axis=1) == a.shape[1])
```

```python
a = torch.tensor([[2, 0, 2], [1, 1, 0]])
B, K = len(a), 4
offset = torch.arange(B, device=a.device)[:, None] * K
keys = (a + offset).flatten()
counts = torch.bincount(keys, minlength=B*K).reshape(B, K)

# With a 2-D destination, keep the row axis throughout.
out = a.new_zeros((B, K))
out.scatter_add_(1, a, torch.ones_like(a))
assert torch.equal(counts, out)
assert out.tolist() == [[1, 0, 2, 0], [1, 2, 0, 0]]
```

Why `minlength`? The highest key here is 5. Without a lower bound the result has six bins, and reshaping to `(2, 4)` fails. With it, absent classes remain visible. The same code handles a batch with zero votes per row.

> [!WARNING]
> Check `0 <= label < K` **before** adding offsets. With K = 4, label 4 in row 0 and label 0 in row 1 both map to 4. A padding value of −1 in row 1 lands in row 0. The output can have exactly the right shape and still be wrong. Use wide integer keys and check that the product fits.

### Which approach fits?

For B rows of N votes, flat counting takes O(BN + BK) work and stores BN keys plus BK counts. A one-hot array followed by a sum also works, but has BNK entries. At B = 32, N = 1,024 and K = 4,096 that is 134 million entries for 131,072 output cells. Direct scatter avoids the flat keys. If even the output is too large, count only observed keys with `unique(..., return_counts=True)`.

The same trick builds a **confusion matrix**. Replace the row with the true class and the column with the predicted class. The diagonal counts correct predictions.

```python
truth, pred = np.array([0, 1, 1, 2]), np.array([0, 2, 2, 1])
key = truth * 3 + pred
cm = np.bincount(key, minlength=9).reshape(3, 3)
mt = torch.bincount(torch.as_tensor(key), minlength=9).reshape(3, 3)
assert cm.tolist() == mt.tolist() == [[1, 0, 0], [0, 0, 2], [0, 1, 0]]
```

### Find an idiom by the result you want

| If you need… | Start with… |
|---|---|
| The same operation on many rows | [Shapes, axes and views](#/gym/pytorch-numpy/idiom_shapes) |
| One item per row, top k, ranks or bins | [Gather, sort and search](#/gym/pytorch-numpy/idiom_select) |
| One result per group, including repeated IDs | [Weights, sparse keys and segments](#/gym/pytorch-numpy/idiom_groups) |
| Rolling sums, intervals or variable lengths | [Windows and prefix sums](#/gym/pytorch-numpy/idiom_scans) |
| All pairs, attention or a linear solve | [Matrix operations](#/gym/pytorch-numpy/idiom_products) |
| A probability or average over valid entries | [Masks and stable reductions](#/gym/pytorch-numpy/idiom_masks) |
| Independent examples, gradients or a safe copy | [Batching and autograd](#/gym/pytorch-numpy/idiom_gradients) |
