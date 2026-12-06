# Hints for Tokens processed between two steps

## Hint 1

How would you answer a query if you knew the total of every **prefix** of the list?

## Hint 2

Let `prefix[i]` be the sum of `tokens[0..i-1]`, so `prefix` has `n + 1` entries and `prefix[0] = 0`. Then the sum of `tokens[l..r]` is `prefix[r + 1] - prefix[l]`.

## Hint 3

Build `prefix` in one loop (or with `itertools.accumulate(tokens, initial=0)`), then answer each query with one subtraction.
