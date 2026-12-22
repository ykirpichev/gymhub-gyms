## Hint 1

Compute the ratio `mix / source` once per step, with 0 where `source` is 0.

## Hint 2

Don't feed the corrected probabilities into the next correction. Always start from the original `probs`.

## Hint 3

With NumPy a step is a multiplication, a row sum, a division and a column mean.
