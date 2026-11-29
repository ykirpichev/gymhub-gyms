#### Idea
Flatten the two-level loop (tiles, then K iterations) into one range and cut the range evenly. Converting a block's
range back to segments is a walk with a division: tile `x // iters`, clipped at the tile's end.

#### Why it matters
Every block does the same number of MMA iterations (within one), so every SM finishes at the same time for *any*
shape. Tile-per-block scheduling is the special case `blocks = tiles`, split-K the case of one tile; stream-K needs no
tuning to move between them.

#### The fix-up
A tile whose iterations are shared by several blocks ends with several partial accumulators. One block (the one that
finishes the tile) owns the epilogue; the others write their partials to a workspace and signal it. With at most one
split per block boundary, the fix-up is small compared with the work saved.

#### Pitfalls
- Using floating point for the cut points: use integer arithmetic so that the ranges tile the work exactly.
- Emitting empty segments when a boundary falls exactly on a tile edge.
