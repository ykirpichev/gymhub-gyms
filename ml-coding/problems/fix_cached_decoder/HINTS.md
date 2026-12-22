## Hint 1
Start with one chunk, where the cache plays no role. Compare with a slow, direct implementation of the formulas, once with `n_kv_heads == n_heads` and once with fewer.

## Hint 2
Then feed one token at a time and print `positions` and `mask`. Which position does the third token get? How many earlier tokens may it see?

## Hint 3
If all shapes, positions and masks are right and the error is still about `1e-3`, look at what happens to a number when it is written into the cache.
