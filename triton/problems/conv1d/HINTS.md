# Hints for 1D convolution

Each `## Hint` section is revealed one at a time by `gpu-gym hint conv1d`.

## Hint 1

Triton: `k` is a runtime value, and `for j in range(0, k):` works. Inside it, load `a + index + j` with the mask and `w + j` as a scalar, and accumulate into `tl.zeros([BLOCK_SIZE], dtype=tl.float32)`.

## Hint 2

Mask on the output count `N - K + 1`, not on `N`.

## Hint 3

Make the block larger (256 to 1024) so each program reuses more of what it loads.
