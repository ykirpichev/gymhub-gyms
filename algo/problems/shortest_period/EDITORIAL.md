#### The idea
The **prefix function** is the heart of Knuth-Morris-Pratt: on a mismatch the pattern falls back along borders instead
of restarting, so no character is read twice. Here it answers a question about the string itself: borders and periods
are two views of the same structure. The amortised bound is a potential argument: `k` goes up by at most `n` in total,
and every fallback step lowers it by at least one.

```mermaid
flowchart LR
    A["k = pi[i - 1]"] --> B{"s[i] == s[k]?"}
    B -->|"yes"| C["pi[i] = k + 1"]
    B -->|"no, k > 0"| D["k = pi[k - 1]"]
    D --> B
    B -->|"no, k = 0"| E["pi[i] = 0"]
```

#### A solution
```python
def solve(s):
    n = len(s)
    pi = [0] * n
    k = 0
    for i in range(1, n):
        c = s[i]
        while k and c != s[k]:
            k = pi[k - 1]
        if c == s[k]:
            k += 1
        pi[i] = k
    return [i + 1 - pi[i] for i in range(n)]
```

#### What it costs
`O(n)` time, `O(n)` memory. Checking every candidate period directly is `O(n²)` per prefix. The same function finds
a pattern `P` in a text `T` in `O(|P| + |T|)` by running it over `P + "#" + T`.

#### Pitfalls
- Falling back with `k = k − 1` instead of `k = pi[k − 1]`: quadratic, and wrong.
- Assuming the period must divide the length: `abcab` has period `3`.
- Resetting `k` to `pi[i − 1]` inside the loop when it already holds that value (harmless) or to `0` (wrong).
