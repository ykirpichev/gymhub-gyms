# Hints for causal flash attention

Each `## Hint` section is revealed one at a time by `gpu-gym hint causal_attention`.

## Hint 1

In Triton the loop is `for start in range(0, (qt + 1) * BLOCK_N, BLOCK_M)`, with `BLOCK_N` a multiple of `BLOCK_M`. Compute `s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale`, then `s = tl.where(offs_n[:, None] >= start + offs_m[None, :], s, float("-inf"))`, and mask key columns at or past `L` the same way. Launch the longest query tiles first by reversing the program id: `qt = tl.num_programs(0) - 1 - tl.program_id(0)`.

## Hint 2

`d` need not be a power of two: pad the head dimension to `BLOCK_D` and mask it on every load and store.

## Hint 3

The online softmax: `m_new = max(m, rowmax(s))`, `alpha = exp(m - m_new)`, `l = l * alpha + rowsum(p)`, `acc = acc * alpha + p @ v`.
