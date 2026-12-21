#### The idea
A permute moves no data. It reorders the shape and the strides *together*, so the new axis `k` is old axis
`perm[k]` with its old stride. Contiguity then means: do these strides equal the row-major strides of the new
shape? Axes of size 1 are skipped, because their stride is never used to step anywhere.

#### A solution
```python
def _row_major(shape: list[int]) -> list[int]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def solve(shape: list[int], perm: list[int]) -> tuple[list[int], list[int], bool]:
    strides = _row_major(shape)
    new_shape = [shape[p] for p in perm]
    new_strides = [strides[p] for p in perm]
    expected = _row_major(new_shape)
    contiguous = all(size == 1 or got == want for size, got, want in zip(new_shape, new_strides, expected))
    return (new_shape, new_strides, contiguous)
```

#### Why it matters
A permute changes metadata. A subsequent view can merge adjacent axes when the stride of the outer axis equals the inner stride times the inner size, ignoring singleton axes. Splitting a single axis is also possible. For example, splitting the last axis of a noncontiguous `(3, 2, 4)` tensor into two axes of size two can share storage even when flattening would need a copy.

#### Pitfalls
- Permuting the shape and recomputing row-major strides for it: that describes a copy, not the view.
- Calling a single-element or size-1 axis a contiguity breaker: PyTorch ignores their strides too.
