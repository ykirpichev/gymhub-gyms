# Hints for fused swiglu

Each `## Hint` section is revealed one at a time by `gpu-gym hint swiglu`.

## Hint 1

In Triton use a 2D program grid `(rows, cdiv(cols, BLOCK))`. Load the gate from `x + r * 2 * cols + offs` and the up value from the same pointer plus `cols`. `tl.sigmoid(g)` gives `1 / (1 + exp(-g))`.

## Hint 2

`silu(g) = g * sigmoid(g)`.

## Hint 3

Count bytes: 8 read and 4 written per output. That is the floor; measure against it.
