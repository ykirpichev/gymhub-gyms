#### Idea
Count, scan, scatter. The scan of the histogram turns "how many keys have digit d" into "where bucket d starts", and
a running cursor per bucket keeps equal digits in input order.

#### The parallel version
- The histogram is privatized per block and merged, as in the parallel patterns track.
- The cursor is the sequential part. In parallel, each key needs its rank among the earlier keys with the same
  digit: a per-digit prefix count inside the tile (cheap for 16 or 256 digits with warp ballots) plus the bucket's
  running offset across tiles.
- Three passes of the tests above sort `[5, 2, 7, 0, 6, 3]` completely, one bit at a time; stability is what makes
  the later passes keep the earlier order.

#### Pitfalls
- An unstable scatter (for example racing `atomicAdd`s on the cursors) still buckets the keys correctly for this pass
  but destroys the order from earlier passes, so the final result is wrong.
- Signed integers and floats need a key transform first (flip the sign bit; for negative floats flip all bits).
