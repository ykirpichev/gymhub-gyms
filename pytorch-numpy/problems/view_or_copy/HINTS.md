## Hint 1

Ask of each expression: can the result be described by the same buffer with a new offset, shape and strides? If yes, it is a view.

## Hint 2

Indexing with a list or a mask picks arbitrary elements, which no single stride can describe.
