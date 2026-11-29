## Hint 1

A tile is a view: it has the same strides as the matrix and a different starting offset.

## Hint 2

Clip the tile's extent against `M` and `N`.
