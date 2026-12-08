# Hints for One training job per node at the least cost

## Hint 1

Subtracting a constant from one whole row (or column) changes every assignment's cost by the same amount. Why does that mean the optimal assignment does not change?

## Hint 2

Keep row potentials `u` and column potentials `v` with `cost[i][j] − u[i] − v[j] >= 0`. Zero entries ("tight")
are the only ones the current matching may use.

## Hint 3

Insert rows one by one. Track `minv[j]`, the smallest slack from the reached rows to each unreached column, and the
column it came from. Add the smallest `minv` to the reached rows' `u`, subtract it from the reached columns' `v`,
step to the newly tight column; stop at a free column and flip the path back.
