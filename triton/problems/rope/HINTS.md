# Hints for rotary embeddings (rope)

Each `## Hint` section is revealed one at a time by `gpu-gym hint rope`.

## Hint 1

In Triton, give each program one token and all its heads: `h = tl.arange(0, BLOCK_H)[:, None]`, `i = tl.arange(0, BLOCK_HALF)[None, :]`. Load `c` and `s` as `(1, BLOCK_HALF)` rows and let broadcasting apply them to every head.

## Hint 2

The first half of a head is `x + base + i`, the second is `x + base + half + i`, with `base = t * H * D + h * D`.

## Hint 3

`H` and `D / 2` need not be powers of two: pad the block and mask both dimensions.
