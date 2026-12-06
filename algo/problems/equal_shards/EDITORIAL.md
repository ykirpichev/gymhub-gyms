#### The idea
Plain backtracking assigns each layer to one of `k` devices: `k^n` leaves. Two observations shrink this a lot.

1. **Fill devices one at a time.** Only the set of used layers matters: the devices filled so far are exactly full, and
   the current one holds `used_sum % target`. So a state is a bitmask of used layers, and there are only `2^n` of them.
2. **Memoize failures.** If a mask cannot be completed once, it cannot be completed by any other path that reaches it.
   With a cache, each mask is expanded once, so the search is `O(2^n · n)`.

Sorting sizes in descending order and skipping a layer whose size equals the previous failed one are further prunings,
useful when the cache is too large to keep.

#### A solution
```python
from functools import lru_cache


def solve(sizes, k):
    total = sum(sizes)
    if total % k:
        return False
    target = total // k
    if max(sizes) > target:
        return False
    n = len(sizes)
    full = (1 << n) - 1
    sums = [0] * (1 << n)                 # sum of the layers in each mask
    for mask in range(1, 1 << n):
        low = mask & -mask
        sums[mask] = sums[mask ^ low] + sizes[low.bit_length() - 1]

    @lru_cache(maxsize=None)
    def can(mask):
        if mask == full:
            return True
        fill = sums[mask] % target
        for i in range(n):
            if not mask & (1 << i) and fill + sizes[i] <= target:
                if can(mask | (1 << i)):
                    return True
        return False

    return can(0)
```

#### What it costs
At most `2^n` masks, each tried with `n` layers: `O(2^n · n)` time, `O(2^n)` memory. For `n = 18` that is about 4.7
million steps. Without the cache, an impossible instance explores every ordering of every device's layers.

#### Pitfalls
- Assigning layers to devices in every order: the same split is found `k!` times over.
- Forgetting the cheap checks (`total % k`, a layer above the target) that end most impossible instances at once.
- Recursion depth: the depth is at most `n`, so it is fine here, but a version that recurses per device and per layer
  can go deeper.

#### Follow-ups
- Minimize the largest device total instead of requiring equality. With contiguous layers this is binary search on the
  answer ("Balance pipeline stages"); without contiguity it is NP-hard, and the bitmask DP still works for small `n`.
- Return the split itself: store, for each successful mask, the layer that led to success.
