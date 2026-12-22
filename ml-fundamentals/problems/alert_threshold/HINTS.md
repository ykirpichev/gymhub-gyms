## Hint 1

Start from the cost of reviewing nothing: the sum of all fraud amounts. Each review adds `review_cost` and removes `catch_rate * amount` if it is fraud.

## Hint 2

Sort by score, highest first, and consider a threshold only where the next score is different.

## Hint 3

Going past `capacity` in the middle of a tied block makes the whole block impossible.
