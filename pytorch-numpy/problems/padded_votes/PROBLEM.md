# Weighted votes with padding

Implement `solve(labels, weights, k)` using NumPy. Each input is a rectangular list of shape `(B, N)` with B at least one and N possibly zero. Labels are integers in `[0, k)` or −1 for padding. Weights are finite numbers and k is positive.

Return a nested list of shape `(B, k)`. Sum the weights for each class in each row, ignoring padding. Leave absent classes at zero. Try to use a single histogram and avoid a `(B, N, k)` temporary.

For `labels = [[1, 1, 0], [-1, 0, 2]]`, `weights = [[2, 3, 1], [99, 4, 5]]` and `k = 3`, return `[[1, 5, 0], [4, 0, 5]]`.
