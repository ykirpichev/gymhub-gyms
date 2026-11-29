## Hint 1

Keep `load_end[t]` and `math_end[t]`.

## Hint 2

`load_start[t] = max(load_end[t - 1], math_end[t - stages])`, leaving out terms that do not exist.
