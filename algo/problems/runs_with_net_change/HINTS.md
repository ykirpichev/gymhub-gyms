# Hints for Runs of steps with a given net loss change

## Hint 1

Write the run sum as a difference of two prefix sums. For a fixed end `r`, which start positions `l` work?

## Hint 2

`prefix[l] = prefix[r + 1] - k`. So the number of runs ending at `r` is the number of earlier prefixes with that value.

## Hint 3

Keep a dictionary `seen[value]` = how many prefixes so far had that value, starting with `seen[0] = 1` (the empty prefix). For each new prefix `p`: add `seen.get(p - k, 0)` to the answer, then `seen[p] += 1`.
