## Hint 1
Write `take(name, *shape)`: look the tensor up, check its shape, remember that it was used. After the conversion, any name that was not used is unknown.

## Hint 2
Work on rows before transposing. The rows of `q_proj` are `H` groups of `d` outputs. Reshape to `(H, 2, d // 2, D)`: the axis of size 2 separates coordinate `j` from `j + d/2`.

## Hint 3
Swapping those two middle axes and reshaping back to `(H * d, D)` interleaves the pairs. The keys need the same with `G` heads.
