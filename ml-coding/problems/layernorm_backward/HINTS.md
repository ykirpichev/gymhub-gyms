## Hint 1

`dbeta` and `dgamma` are sums over the batch: `dy` and `dy * xhat`.

## Hint 2

Let `g = dy * gamma` and `rstd = 1 / sqrt(var + eps)`. Per row,
`dx = rstd * (g - mean(g) - xhat * mean(g * xhat))`.

## Hint 3

Check your formula against a central difference on a few coordinates.
