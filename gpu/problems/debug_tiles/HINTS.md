# Hints for debug_tiles

Each `## Hint` section is revealed one at a time by `gpu-gym hint debug_tiles`.

## Hint 1

Start with the example. `N` is 2, so what is `N / T`? How many blocks run?

## Hint 2

With `32x80 @ 80x32`, a row of `A` is 80 long. Look at the number that `row` is multiplied by. Why did the square tests pass?

## Hint 3

In the same test, `K` is 80, so the third step along `K` has only 16 columns left. The other 16 cells of `As` are not written in that step. What do they still hold?

## Hint 4

There is one `__syncthreads()` in the loop, after the loads. Follow a fast warp: it finishes its sum, goes to the next step and writes into the tile. Who says that the slow warps have finished reading?
