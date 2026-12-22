Sorting costs `O(n log n)` and the sweep `O(n)`. Recomputing the cost for every candidate threshold is `O(n²)`, 4 × 10¹⁰ steps on the large case.

The second and third cases are the ones that reach production. A threshold that looks best halfway through a tied block can't be deployed, because the live rule flags the whole block. Models with few distinct scores (trees with few leaves, rounded scores) hit this all the time.

Amounts differ, so the best threshold on *money* is not the best threshold on *counts*. If amounts vary a lot, rank by expected loss `p · amount` instead of `p`.
