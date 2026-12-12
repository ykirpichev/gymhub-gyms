# A training loop you can check

A classifier makes one very confident mistake and the logged loss jumps to infinity. Build a full-batch training loop that records a finite loss even when a target probability rounds to zero. Compute log probabilities from shifted logits in float64.

- `X`: `N × D` inputs; `y`: `N` class labels in `0 .. C-1`.
- `W1` (`D × H`), `b1` (`H`), `W2` (`H × C`), `b2` (`C`): the initial parameters.
- `lr`, `steps`.

The model is `logits = tanh(X @ W1 + b1) @ W2 + b2`, and the loss is the mean softmax cross-entropy. At each of the
`steps` steps: compute the loss and the gradients of all four parameters at the current parameters, record the loss,
then update every parameter with `p -= lr * grad`.

Return `[losses, accuracy]`: the list of `steps` recorded losses and the training accuracy (fraction of `argmax` of
the logits equal to `y`, ties to the lower class) of the **final** parameters.
