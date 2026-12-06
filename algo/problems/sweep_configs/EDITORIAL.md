#### The idea
Backtracking builds a solution one decision at a time and walks the tree of partial solutions depth first:

1. **Choose** a value for the next parameter.
2. **Check** the constraints that just became decidable. If one fails, abandon this branch: this is pruning.
3. **Explore** the remaining parameters recursively.
4. **Unchoose**, and try the next value.

A forbidden pair becomes decidable as soon as its later parameter is set, so the check right after each choice catches
it at the shallowest possible depth. One broken pair between the first two parameters removes a whole subtree of
`6^7` leaves in the benchmark at once.

```mermaid
flowchart TD
    R["lr = ?"] --> A["lr = 1e-3"]
    R --> B["lr = 1e-4"]
    A --> A1["batch = 32"]
    A --> A2["batch = 256: forbidden, pruned"]
    A1 --> A11["opt = sgd: forbidden"]
    A1 --> A12["opt = adam: valid"]
```

#### A solution
```python
def solve(space, forbidden):
    index = {name: i for i, (name, _) in enumerate(space)}
    banned = set()
    for (na, va), (nb, vb) in forbidden:
        i, j = index[na], index[nb]
        if i > j:
            (i, va), (j, vb) = (j, vb), (i, va)
        banned.add((i, repr(va), j, repr(vb)))       # i < j: checked when j is set
    out = []
    chosen = []

    def place(j):
        if j == len(space):
            out.append(list(chosen))
            return
        for v in space[j][1]:
            key = repr(v)
            if any((i, repr(chosen[i]), j, key) in banned for i in range(j)):
                continue                                # prune the whole subtree
            chosen.append(v)
            place(j + 1)
            chosen.pop()

    place(0)
    return out
```

`repr` makes the keys hashable and keeps `1` and `"1"` apart.

#### What it costs
In the worst case backtracking is as large as the output plus the pruned frontier: each visited node costs `O(p)` for
the check, where `p` is the number of parameters. The full product is `O(∏ |values|)` nodes no matter how many are
valid. Pruning makes the cost proportional to the valid prefixes instead.

#### Pitfalls
- Appending `chosen` itself instead of a copy: every recorded configuration then ends up as the same, emptied list.
- Forgetting to undo the choice (`pop`) after the recursive call.
- Checking forbidden pairs only at the leaves, which is correct but gives up all the pruning.

#### Follow-ups
- Count the valid configurations without listing them. When constraints only link neighbouring parameters, this is a
  DP; in general it is as hard as counting solutions of a constraint problem.
- Rules of the form "if `opt = sgd` then `lr >= 1e-3`": the same check, with a predicate instead of a set lookup.
