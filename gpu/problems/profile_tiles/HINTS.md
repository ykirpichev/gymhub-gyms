# Hints for profile_tiles

Each `## Hint` section is revealed one at a time by `gpu-gym hint profile_tiles`.

## Hint 1

Look at the two loads in `acc += As[y][k] * Bs[x][k]`. In one of them, all threads of a warp read the same word. In the other one, each reads a different word. Which words?

## Hint 2

`Bs[x][k]` is word `x * 32 + k`. Modulo 32 that is `k`, for every `x`.

## Hint 3

Make `x` the last index of the array, so that neighbouring threads read neighbouring words. You have to change the line that fills the tile and the line that reads it.
