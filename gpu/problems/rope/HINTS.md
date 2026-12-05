# Hints for rotary embeddings

Each `## Hint` section is revealed one at a time by `gpu-gym hint rope`.

## Hint 1

Use one thread per pair. With `half = D / 2` and `idx` running over `T * H * half`, split it as `i = idx % half`, `th = idx / half` (the `(t, h)` row) and `t = th / H`. The pair is `X[th * D + i]` and `X[th * D + i + half]`, and the angles are `cos[t * half + i]` and `sin[t * half + i]`.

## Hint 2

Launch one thread per rotated pair, `T * H * (D / 2)` threads, rather than one per element of `X`: each pair writes two outputs.

## Hint 3

Use a 2D grid to avoid the divisions: `blockIdx.x` is the token, `threadIdx.y` walks the heads and `threadIdx.x` walks `i`. Load the token's `cos` and `sin` row into shared memory once per block and let all heads read it from there.
