# Batching, gradients and storage boundaries

Sometimes the simplest trustworthy implementation acts on a single example. Start with a squared prediction error for one weight vector. Can you get a separate weight gradient for each training example without writing a backward loop?

### Batch the derivative

```python
x = np.array([[1., 2.], [3., 1.]])
y, w = np.array([1., 5.]), np.array([2., 0.])
expected = 2 * (x @ w - y)[:, None] * x

def loss(weight, row, target):
    return (row @ weight - target).square()

a, b, t = map(torch.from_numpy, (x, y, w))
one_grad = torch.func.grad(loss)
per_example = torch.func.vmap(one_grad, in_dims=(None, 0, 0))(t, a, b)
assert expected.tolist() == per_example.tolist() == [[2., 4.], [6., 2.]]
```

`None` shares the weights. Each zero maps the leading axis of an input. Averaging the two rows gives the gradient of the mean loss. Applying `grad` after reducing would lose the separate contributions. Keep the mapped function free of side effects and data-dependent output lengths. For ordinary matrix operations, use the built-in batch axes first. NumPy `vectorize` is a convenience wrapper around repeated Python calls.

### Decide what should be shared

```python
a = np.array([1., 2.], dtype=np.float32)
t = torch.from_numpy(a)
saved = t.clone()
a[0] = 7.
assert t[0].item() == 7 and saved[0].item() == 1

w = t.clone().requires_grad_()
snapshot = w.detach().clone()
y = w.clone().square().sum()
y.backward()
assert w.grad.tolist() == [14., 4.]
assert not snapshot.requires_grad
```

| Need | Idiom | What to remember |
|---|---|---|
| Wrap a compatible CPU array | `torch.from_numpy(a)` | Both objects see writes. Avoid external mutations during training. |
| New storage, gradient path intact | `w.clone()` | Derivatives flow back to w. |
| Stop gradients | `w.detach()` | Storage stays shared. |
| Save an independent CPU array | `w.detach().cpu().numpy().copy()` | The final copy protects CPU inputs too. |
| Match a tensor's device and dtype | `w.new_zeros((B, D))` | For indices use `torch.arange(B, device=w.device)`. |
| Evaluate a model | `model.eval()` and `with torch.inference_mode():` | Evaluation behavior and gradient tracking are separate controls. |

For training, clear gradients with `optimizer.zero_grad(set_to_none=True)` before an update's first backward pass. When accumulating microbatches of unequal sizes, weight each mean loss by its fraction of the total examples. For a token mean, use valid token counts. See [how batch boundaries can reverse an update](#/gym/pytorch-numpy/token_project). Log detached scalars sparingly because `.item()` can force a device synchronization.

### Shuffle features and targets together

Draw a single permutation and gather every aligned input with it. Local generators keep one experiment's random draws independent of another's. The same seed across libraries need not give the same permutation.

```python
x = np.arange(5)
y = 10 * x
p = np.random.default_rng(42).permutation(len(x))
assert np.array_equal(y[p], 10 * x[p])

a, b = torch.from_numpy(x), torch.from_numpy(y)
g = torch.Generator().manual_seed(42)
i = torch.randperm(len(a), generator=g)
assert torch.equal(b[i], 10 * a[i])
```

### Check a new trick before relying on it

Write a tiny loop as an oracle, use unequal axis lengths, and add a case that breaks the obvious shortcut. Test empty groups and repeated IDs for scatter, ties for selection, and a noncontiguous view for reshaping. For floating outputs, check a meaningful invariant as well as a tolerance. Measure peak memory alongside runtime and synchronize asynchronous device work when timing.
