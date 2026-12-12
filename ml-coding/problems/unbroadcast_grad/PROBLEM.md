# Unbroadcast a gradient

One bias was reused across a batch of examples. Reconstruct the gradient with the same shape as the original bias.

In the forward pass a tensor of shape `shape` was broadcast to the shape of `grad`, the upstream gradient. Return the
gradient for the original tensor: `grad` reduced back to `shape`.

- `grad` is a nested list (any number of dimensions, at least 1).
- `shape` is a list of ints; it is broadcast-compatible with the shape of `grad` (NumPy rules: align from the right,
  a missing or size-1 axis was stretched).

Return a nested list of shape `shape` (a NumPy array is accepted). Example: `grad` of shape `(2, 3)` and
`shape = [3]` (a bias) → the column sums. `shape = [2, 1]` → the row sums, kept as a column.
