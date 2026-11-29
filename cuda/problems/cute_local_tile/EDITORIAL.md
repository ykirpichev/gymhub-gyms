#### Idea
A tile is a **view**: same strides, new origin, clipped extent. No element moves and nothing is copied. Everything
CuTe does with tensors (`local_tile`, `local_partition`, slicing with `_`) is this operation with more modes.

#### What CuTe adds
`local_tile(mA, tile_shape, block_coord, Step<_1, X, _1>{})` also keeps the *remaining* mode as an iteration space:
the result has shape `(BLK_M, BLK_K, k_tiles)`, so `gA(_, _, k)` is the tile for step `k` of the main loop. Partial
tiles are handled by predication in the copy, the counterpart of Triton's `mask=`.

#### Pitfalls
- Recomputing strides for the tile: a view never changes them.
- Forgetting that a leading dimension larger than the row count is legal, which is what makes sub-matrix views free.
