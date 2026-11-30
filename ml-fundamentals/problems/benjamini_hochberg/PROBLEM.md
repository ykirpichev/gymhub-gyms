# Benjamini-Hochberg

Apply the Benjamini-Hochberg procedure at level `q` to the p-values `p` (`m` of them, in any order). Sort them
ascending; find the largest rank `k` (1-based) with `p_(k) ≤ k · q / m`; reject the hypotheses with the `k` smallest
p-values (none if there is no such `k`). Return the **original indices** of the rejected hypotheses, sorted ascending.
Ties in p-value keep their original order.
