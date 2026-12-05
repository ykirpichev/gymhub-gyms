# Hints for layernorm backward

Each `## Hint` section is revealed one at a time by `gpu-gym hint layer_norm_backward`.

## Hint 1

Get `dX` right first: one program per row, the two row means `c1 = sum(xhat * g) / cols` and `c2 = sum(g) / cols`, then `dX = (g - xhat * c1 - c2) * rstd`.

## Hint 2

For `dgamma` and `dbeta`, give each program a group of rows (16 or 32). Accumulate `dY * xhat` and `dY` in two block-sized vectors and store them as one partial row each into scratch tensors made in `solve` with `torch.empty`.

## Hint 3

A second kernel sums the partial rows column by column. The tolerance is 1e-3, so the summation order of FP32 partials is fine.
