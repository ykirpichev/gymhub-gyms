# A tensor autograd engine

The [scalar engine](#/gym/ml-coding/scalar_autograd) followed one number at a time. Write the array version, small but complete enough to train a network: a class `Tensor` that wraps a float64 NumPy array and records what was done to it.

| Member | Behavior |
|---|---|
| `Tensor(data)` | a leaf. `.data` is a float64 array, `.grad` an array of zeros with the same shape |
| `a + b`, `a - b`, `a * b` | elementwise with NumPy broadcasting |
| `a @ b` | matrix product; both have at least 2 dimensions, and leading (batch) dimensions broadcast |
| `a.sum(axis=None, keepdims=False)` | `axis` is `None`, an int or a tuple, possibly negative |
| `a.reshape(shape)`, `a.transpose(axes)` | `shape` and `axes` are tuples of non-negative ints |
| `a.exp()`, `a.log()`, `a.tanh()`, `a.relu()` | elementwise, with `relu'(0) = 0` |
| `a.backward()` | `a` holds one element: add `d a / d t` to `t.grad` for every tensor `t` that `a` was computed from |

In `+`, `-` and `*`, either side may be a Python number.

- A tensor used several times receives the sum over its uses.
- Leaf gradients accumulate over `backward()` calls. Tests read gradients of leaves only, and call `backward()` at most once on each output.
- A graph may be 20,000 operations deep, so a recursive walk fails.
- `.grad` always has the shape of `.data`.

```
x = Tensor([[1., 2., 3.], [4., 5., 6.]])
b = Tensor([1., 0., -1.])
loss = ((x * b) + b).sum()
loss.backward()
b.grad -> [7., 9., 11.]
x.grad -> [[1., 0., -1.], [1., 0., -1.]]
```

`b` was stretched over 2 rows and used twice: each gradient is the column sum of `x` plus 2.

**Follow-ups** (answered in the worked solution)

- How would you add softmax cross-entropy: from these operations, or as one operation of its own?
- Which saved arrays keep memory alive between forward and backward?
- How would you check the engine?
