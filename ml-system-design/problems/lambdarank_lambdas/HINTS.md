## Hint 1

Sort indices by `(-score, index)` to get ranks; sort labels descending for IDCG.

## Hint 2

`rho` is the derivative of the RankNet loss `log(1 + exp(-(s_i - s_j)))` with respect to `s_i`, sign flipped.
