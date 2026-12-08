#### The idea
The **Z-function** reuses what earlier comparisons proved: inside the window `[l, r)`, the text is a copy of the
string's start, so `z[i]` is at least `min(r − i, z[i − l])`, and only characters beyond `r` need comparing. `r`
never moves left, so all comparisons together cost `O(n)`. It solves the same problems as the prefix function
(pattern search, periods) and is often simpler to reason about.

```mermaid
flowchart LR
    A["w = prompt # log"] --> B["z[i] for every i"]
    B --> C["answer[j] = z[|prompt| + 1 + j]"]
```

#### A solution
```python
def solve(prompt, log):
    w = prompt + "#" + log
    n = len(w)
    z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and w[z[i]] == w[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z[len(prompt) + 1:]
```

#### What it costs
`O(|prompt| + |log|)` time and memory. The prefix function gives the same answers with a little more work (it
reports borders ending at each position, not matches starting there).

#### Pitfalls
- Restarting the comparison at `0` for every position: quadratic on repetitive logs.
- Forgetting the separator, so a match runs past the end of the prompt into the log.
- Using `z[i − l]` without capping it at `r − i`: the copy is only guaranteed inside the window.
