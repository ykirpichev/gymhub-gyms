# Hints for Place a tensor-parallel group

## Hint 1

Fix the GPU `i` that is the minimum of the group. The best group with that minimum is the widest one: extend it while the neighbours have at least `free[i]` free.

## Hint 2

So you need, for every `i`, the nearest index on the left with `free < free[i]` and the nearest on the right. A stack of indices with increasing `free` gives all of them in one pass per side: pop while the top is `>= free[i]`; what remains on top is the nearest smaller.

## Hint 3

Each `i` gives a candidate `(free[i] * k, k, left_i)`. Pick the best with the key `(-size, k, start)`. Why can a tie-winning group never be narrower than the widest window of its minimum? (When `size > 0`, a wider window with the same minimum has a strictly larger size.) Handle the all-zero row separately.
