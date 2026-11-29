#### Idea
Invert the two formulas separately. The row gives the lane group (`row % 8`) and the half of the register quad
(`row >= 8`); the column gives the lane inside the group (`col // 2`) and the parity of `i`.

#### Why it matters
A row of the tile lives in **four lanes, two registers each**. So "multiply row `r` by `alpha[r]`" is, for every lane:
`c0, c1 *= alpha[lane / 4]` and `c2, c3 *= alpha[lane / 4 + 8]`. Each lane needs two of the sixteen `alpha` values,
and that is all a flash-attention rescale or a per-row epilogue costs when the layout is known. With `wmma` the layout
is unspecified and the same step needs a store to shared memory and a reload.

#### Pitfalls
- Assuming a lane holds a contiguous piece of one row: it holds a 2 × 2 patch split across two rows that are 8 apart.
- Reusing this map for the A and B operands: they have their own layouts in the manual.
