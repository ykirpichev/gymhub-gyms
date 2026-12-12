#### The idea
Count reads and writes. Eager: every kernel reads its input and writes its output. Fused: only each group's
input and final output touch memory; everything in between stays in registers.

#### A solution
```python
def solve(n: int, nbytes: int, ops: list[str]) -> list[int]:
    size = n
    eager_kernels = eager_bytes = 0
    for op in ops:
        if op == "pointwise":
            eager_kernels += 1
            eager_bytes += 2 * size * nbytes
        elif op == "reduce":
            eager_kernels += 1
            eager_bytes += size * nbytes + nbytes
            size = 1
    groups: list[list[str]] = []
    current: list[str] = []
    for op in ops:
        if op == "break":
            if current:
                groups.append(current)
            current = []
        else:
            current.append(op)
    if current:
        groups.append(current)
    size = n
    fused_bytes = 0
    for group in groups:
        fused_bytes += size * nbytes
        for op in group:
            if op == "reduce":
                size = 1
        fused_bytes += size * nbytes
    return [eager_kernels, eager_bytes, len(groups), fused_bytes]
```

#### What it means
Three elementwise ops fused move a third of the bytes, so they run about three times faster: the typical win
of `torch.compile` on activation, dropout, bias and residual chains. The test with breaks shows why graph breaks
in the middle of a block hurt more than their Python overhead: the tensor makes an extra round trip through
memory at each one.

#### Pitfalls
- Charging a break with a kernel or with traffic of its own: it only splits groups.
- Forgetting that after a reduction the tensor is one element, in both modes.
