#### Approach

The loop is forward, loss, backward, update, with the loss recorded **before** the update (that is what a training log
shows). The backward pass is four lines once you know `dlogits = (P − Y) / N`: the softmax-cross-entropy gradient
with the mean's `1/N` folded in. `tanh'` is `1 − A²`, reusing the saved activation.

#### Checking it

- The first loss of a zero-initialized model is exactly `ln C`.
- On a separable problem the losses must decrease almost monotonically for a small enough `lr`; a loss that rises
  from the first step means a sign error in an update or a gradient.
- With `steps = 0` the function returns no losses and the accuracy of the initial parameters, which tests the
  tie-breaking of `argmax` (NumPy returns the first maximum).

A gradient check on one step (perturb one weight, recompute the loss) confirms the four gradient formulas in a few
lines and is worth doing before you trust any curve.

**Interview focus:** the order of the loop, the gradient of softmax cross-entropy, and the sanity checks.
