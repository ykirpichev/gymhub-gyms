## Hint 1

Keep two numbers while you walk through the layers. A kernel spans `(kernel - 1) * dilation` steps on its own input grid;
the jump says how many input pixels one such step is.

## Hint 2

A layer's stride changes the jump only for the layers after it.
