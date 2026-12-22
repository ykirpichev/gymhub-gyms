## Hint 1
Ask where each value was used. A filter weight is used once per image and output position, a bias once per image and output position, and a padded pixel once per window that covers it. Add over the uses.

## Hint 2
At output position `(i, j)`, the window `x_pad[:, :, i*s:i*s+kH, j*s:j*s+kW]` has shape `N × C_in × kH × kW` and `grad_y[:, :, i, j]` has shape `N × C_out`. One `einsum` gives this position's share of `dweight`, another its share of the padded input's gradient.

## Hint 3
Accumulate the input gradient in an array shaped like `x_pad`, then crop the padding. A slice such as `[padding:-padding]` is empty when `padding` is 0.
