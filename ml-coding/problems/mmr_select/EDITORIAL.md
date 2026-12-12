#### Approach

A greedy loop: at each step evaluate the MMR value of every remaining item against the current selection and take the
best. That is `O(k · n · k)` as written; keeping, for each item, its running maximum similarity to the selection
makes it `O(k · n)`, because adding one item only requires `max(old, sim[i][new])`.

`lam = 1` is ranking by relevance, `lam = 0` is pure novelty. Values around 0.5 to 0.7 are typical. The same idea
appears as determinantal point processes in feed ranking and as "don't retrieve five chunks of the same paragraph"
in RAG.

**Interview focus:** the greedy loop, the incremental max, and choosing `lam`.

#### Worked solution

```python
def solve(rel: list[float], sim: list[list[float]], k: int, lam: float) -> list[int]:
    selected: list[int] = []
    rest = list(range(len(rel)))
    while len(selected) < k:
        def value(i: int) -> float:
            penalty = max((sim[i][j] for j in selected), default=0.0)
            return lam * rel[i] - (1 - lam) * penalty
        best = max(rest, key=lambda i: (value(i), -i))
        selected.append(best)
        rest.remove(best)
    return selected
```
