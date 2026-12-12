## Hint 1

Check the order of events. Which parameters produced the loss, and which parameters should produce the final accuracy? Compute the log probabilities before exponentiating them.

## Hint 2

With `P` the softmax probabilities and `Y` the one-hot labels, `dlogits = (P - Y) / N`.

## Hint 3

`dW2 = A.T @ dlogits`, `dA = dlogits @ W2.T`, `dZ = dA * (1 - A**2)`, `dW1 = X.T @ dZ`; biases sum over rows.
