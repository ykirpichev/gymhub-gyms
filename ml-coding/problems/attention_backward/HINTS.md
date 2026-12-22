## Hint 1
Work backwards through named arrays and write one line for each: the merged heads, then `P` and `V`, then `S`, then `Q` and `K`, then the weights. Check every shape against the forward array.

## Hint 2
For one softmax row `p` with upstream gradient `g`, the gradient of the scores is `p * (g - (g * p).sum())`. No Jacobian is needed. Where `p` is 0, so is the result, which takes care of the mask.

## Hint 3
`x` feeds `Q`, `K` and `V`, so its gradient has three terms: `dQ @ wqᵀ + dK @ wkᵀ + dV @ wvᵀ`, with the heads merged first.
