## Hint 1

First sum away the leading axes that `shape` does not have.

## Hint 2

Then, for every remaining axis where `shape` has 1 and `grad` does not, sum with `keepdims=True`.
