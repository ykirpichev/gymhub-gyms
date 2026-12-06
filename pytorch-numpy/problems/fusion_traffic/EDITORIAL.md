#### The idea
Count reads and writes. Eager: every kernel reads its input and writes its output. Fused: only each group's
input and final output touch memory; everything in between stays in registers.

#### A solution
```python
def solve(n, nbytes, ops):
    size, ek, eb = n, 0, 0
    for op in ops:
        if op == "pointwise":
            ek, eb = ek + 1, eb + 2 * size * nbytes
        elif op == "reduce":
            ek, eb, size = ek + 1, eb + size * nbytes + nbytes, 1
    groups, cur = [], []
    for op in ops + ["break"]:
        if op == "break":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(op)
    size, fb = n, 0
    for g in groups:
        fb += size * nbytes
        if "reduce" in g:
            size = 1
        fb += size * nbytes
    return [ek, eb, len(groups), fb]
```

#### What it means
Three elementwise ops fused move a third of the bytes, so they run about three times faster: the typical win
of `torch.compile` on activation, dropout, bias and residual chains. The test with breaks shows why graph breaks
in the middle of a block hurt more than their Python overhead: the tensor makes an extra round trip through
memory at each one.

#### Pitfalls
- Charging a break with a kernel or with traffic of its own: it only splits groups.
- Forgetting that after a reduction the tensor is one element, in both modes.
