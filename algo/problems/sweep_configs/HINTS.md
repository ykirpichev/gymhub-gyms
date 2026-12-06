# Hints for Valid configurations for a hyperparameter sweep

## Hint 1

Write `place(i, chosen)`: if `i == len(space)`, record a copy of `chosen`; otherwise try each value of parameter `i`, recurse, and undo the choice.

## Hint 2

Index the forbidden pairs by parameter position: for parameter `i`, keep the pairs whose other parameter comes earlier. Then the check after choosing a value of `i` only looks at those.

## Hint 3

Turn each forbidden pair into a set of `(i, value, j, value)` keys with `j < i`. After choosing value `v` for parameter `i`, the choice is invalid if `(j, chosen[j], i, v)` is in the set for some `j < i`.
