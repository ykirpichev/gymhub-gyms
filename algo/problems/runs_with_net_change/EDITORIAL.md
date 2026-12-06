#### The idea
Let `P[i]` be the sum of the first `i` changes, with `P[0] = 0`. A run `l..r` sums to `k` exactly when

$$P_{r+1} - P_l = k \iff P_l = P_{r+1} - k.$$

So the runs ending at `r` correspond one to one with earlier prefix values equal to `P[r + 1] - k`. A dictionary that
counts how often each prefix value has appeared answers that in `O(1)`.

The empty prefix `P[0] = 0` must be in the dictionary before the loop starts; it stands for runs that begin at index 0.

#### A solution
```python
def solve(deltas, k):
    seen = {0: 1}           # the empty prefix
    prefix = 0
    runs = 0
    for d in deltas:
        prefix += d
        runs += seen.get(prefix - k, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return runs
```

#### What it costs
`O(n)` expected time and `O(n)` memory. All pairs `(l, r)` with a running sum is `O(n²)`.

#### Pitfalls
- Forgetting `seen[0] = 1`, which misses every run that starts at the first evaluation.
- Updating `seen[prefix]` **before** the lookup: with `k = 0` the run would match itself and count an empty run.
- Reaching for a sliding window. It needs the window sum to move monotonically with its ends, which only holds for
  non-negative values.

#### Follow-ups
- The longest run with net change `k`: store the **first** index at which each prefix value appears instead of a count.
- Runs whose sum is divisible by `m`: key the dictionary by `prefix % m`.
