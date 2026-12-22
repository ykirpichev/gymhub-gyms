## Hint 1

Keep a stack of blocks `[sum of labels, weight, number of distinct scores]`. Push a point, then merge while the previous block's mean is not smaller.

## Hint 2

Compare means by cross-multiplying (`s1 * w2 >= s2 * w1`) to stay exact with integer labels.

## Hint 3

Expand the blocks to one value per distinct score, then use `np.interp`.
