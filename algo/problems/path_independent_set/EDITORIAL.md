#### The idea
The recurrence comes from asking what the optimum does with the last stage; it has only two options, and each leaves
a smaller instance of the same problem. Filling the table bottom-up is `O(n)`. The table holds values, not choices,
but the choice can be read back: at prefix `i`, the last stage was used exactly when skipping it is worse. Walking
back from the end recovers one optimal set in another `O(n)` pass.

```mermaid
flowchart LR
    A["best[i - 2]"] -->|"+ values[i - 1]: take stage i - 1"| C["best[i]"]
    B["best[i - 1]"] -->|"skip stage i - 1"| C
```

#### A solution
```python
def solve(values):
    n = len(values)
    best = [0] * (n + 1)                   # best[i]: best total for the first i stages
    if n:
        best[1] = values[0]
    for i in range(2, n + 1):
        best[i] = max(best[i - 1], best[i - 2] + values[i - 1])
    chosen = []
    i = n
    while i >= 1:
        if i >= 2 and best[i] == best[i - 1]:
            i -= 1                         # stage i - 1 skipped
        elif i == 1 and best[1] == 0:
            i -= 1
        else:
            chosen.append(i - 1)
            i -= 2
    return chosen[::-1]
```

#### What it costs
`O(n)` time and `O(n)` memory for the table. The best total alone needs only the last two entries, `O(1)` memory;
recovering the stages is what needs the whole table (or a bit per stage). The same "fill, then walk back" pattern
recovers the items of a knapsack or the alignment of an edit distance.

#### Pitfalls
- Taking the largest value first: `[5, 6, 5]` gives `6`, but `5 + 5 = 10` is better.
- Taking every other stage: `[9, 1, 1, 9]` needs stages `0` and `3`.
- Reading the choice from the wrong comparison during the walk back and returning two neighbours.
