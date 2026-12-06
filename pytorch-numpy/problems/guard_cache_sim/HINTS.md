## Hint 1

Keep `first_sizes = {rank: sizes}` and `dynamic = {rank: set of dims}`; update them before the lookup.

## Hint 2

A hit test: `e_dtype == dtype and len(pattern) == len(shape) and all(p == -1 or p == s for p, s in zip(pattern, shape))`.
