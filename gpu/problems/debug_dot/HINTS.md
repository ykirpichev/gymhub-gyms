# Hints for Find the bugs: dot product

Each `## Hint` section is revealed one at a time by `gpu-gym hint debug_dot`.

## Hint 1

Every case prints NaN or a meaningless number at first. Look at the only line that touches `out`: what does it add to, and who put a value there before the call?

## Hint 2

`part` has 32 entries. With 256 threads per block, how many warps write to it, and how many lanes read from it?

## Hint 3

Warp 0 reads the entries that warps 1 to 7 write. What makes sure they have written them by then?

## Hint 4

If the cases up to `n=256` pass and `n=1000` fails, the reduction inside a block is right. What happens when two blocks run `out[0] += sum` at the same moment?
