## Hint 1

A discarded document already has at least `k` documents ahead of it. Can later arrivals improve its position?

## Hint 2

Merge the old winners and the new scores with absolute document IDs. Rank those candidates together.

## Hint 3

For `np.lexsort` the final key is primary. Use decreasing score followed by increasing ID.
