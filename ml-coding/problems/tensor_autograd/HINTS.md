## Hint 1
Give each result a tuple of parents and a function that takes the result's gradient and returns one gradient per parent. `backward` then needs a single loop.

## Hint 2
Write `unbroadcast(grad, shape)` once, sum over added leading axes and stretched axes, and use it for `+`, `-`, `*` and the batch dimensions of `@`.

## Hint 3
For the order, run a depth-first search with an explicit stack of `(node, children_done)` pairs. Append a node to the order when it is popped the second time, then walk the order backwards.

## Hint 4
For `sum` with `keepdims=False`, put the lost axes back with `np.expand_dims` before broadcasting to the input's shape. For `transpose(axes)`, the inverse permutation is `np.argsort(axes)`.
