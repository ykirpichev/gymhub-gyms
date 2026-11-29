#### Idea
The warp is 8 groups of 4 lanes. For A and C, the group picks the row (and the row 8 below it); the lane within the
group picks a pair of neighbouring columns. B is the same picture transposed: the group picks the column. Across the 32
lanes each element of each matrix is held exactly once: 32 × 8 = 256 = 16 × 16 for A, 32 × 4 = 128 = 16 × 8 for B and C.

#### Where you need it
- **Epilogue**: lane `l` stores `c0, c1` to row `group` and `c2, c3` to row `group + 8`, columns `2t` and `2t + 1`. A
  16 × 8 output therefore leaves the warp as pairs of adjacent floats, which coalesce.
- **Loading**: `ldmatrix` fills exactly these positions from 8 × 8 blocks of 16-bit values in shared memory. Without
  it, each lane would compute eight addresses.
- **Fused operations**: anything applied per element (bias by column, row scaling) needs the element's row and column,
  which this map gives.

#### Pitfalls
- Assuming lane `l` owns "row `l`": no lane owns a full row of anything.
- Reusing this map for another shape. `m16n8k8`, the integer variants and Hopper's `wgmma` (whose A and B come from
  shared memory, and whose accumulator is spread over 128 threads) each have their own.
