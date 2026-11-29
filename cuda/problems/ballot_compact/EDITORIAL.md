#### Idea
A scan of the keep flags would give each lane its slot, but inside one warp the ballot already holds all the flags in
one register. Masking off the bits at and above the lane and counting the rest is the exclusive prefix count, in two
instructions.

#### Across warps
Each warp also needs a base offset. Either scan the per-warp counts (`__popc(mask)`) across the block and the grid, or
claim space with one `atomicAdd(&cursor, __popc(mask))` by the warp's first lane. The atomic version is simple and
fast but does not preserve the order of the input between warps.

#### Pitfalls
- `1u << 32` is undefined in C: build "the bits below lane `i`" as `(1u << i) - 1`, which never shifts by 32.
- Calling the ballot inside the `if (pred)`: the lanes that fail the test would miss the instruction.
