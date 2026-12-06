## Hint 1

Build a dict from name to instruction, then a depth-first search from `output` that appends a node after its arguments: that list is a topological order.

## Hint 2

Evaluate in that order. Then set `grad[output] = 1` and walk the order backwards, adding each node's local derivative times its gradient into its arguments' gradients.

## Hint 3

For `"tanh"`, the derivative is `1 - t * t` where `t` is the node's value; for `"exp"` it is the value itself.
