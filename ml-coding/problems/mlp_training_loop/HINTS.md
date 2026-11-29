## Hint 1

With `P` the softmax probabilities and `Y` the one-hot labels, `dlogits = (P - Y) / N`.

## Hint 2

`dW2 = A.T @ dlogits`, `dA = dlogits @ W2.T`, `dZ = dA * (1 - A**2)`, `dW1 = X.T @ dZ`; biases sum over rows.
