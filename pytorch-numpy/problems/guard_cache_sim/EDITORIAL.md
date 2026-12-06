#### The idea
Two kinds of state: what has been seen to vary (per rank, only ever grows) and the list of compiled entries.
Update the first, then look up in the second, then compile only on a miss with room left.

#### A solution
```python
def solve(calls, limit):
    first, dynamic, entries = {}, {}, []
    compiles = eager = 0
    for shape, dtype in calls:
        rank = len(shape)
        if rank not in first:
            first[rank], dynamic[rank] = list(shape), set()
        else:
            dynamic[rank] |= {d for d, (a, b) in enumerate(zip(first[rank], shape)) if a != b}
        if any(dt == dtype and len(p) == rank and all(q == -1 or q == s for q, s in zip(p, shape)) for dt, p in entries):
            continue
        if len(entries) >= limit:
            eager += 1
            continue
        entries.append([dtype, [-1 if d in dynamic[rank] else s for d, s in enumerate(shape)]])
        compiles += 1
    return [compiles, eager, entries]
```

#### What it teaches
Run the varying-length test by hand: the first call compiles `[8, 128]`, the second sees dimension 1 vary and
compiles `[8, -1]`, and everything after with batch 8 hits it. The batch size change to 16 makes dimension 0
dynamic too, but the cache is full, so those calls run eagerly. In a real run that is the "fast, then not"
pattern. The fixes are the ones the log suggests: mark the varying dimension dynamic up front, or make the sizes
come from a small set.

#### Pitfalls
- Marking dimensions dynamic only when compiling: the tracking must also happen on calls that hit.
- Counting a hit as a compile, or checking the limit before the lookup.
