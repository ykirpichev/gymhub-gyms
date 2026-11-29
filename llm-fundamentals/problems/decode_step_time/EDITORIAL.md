#### Approach

Two terms and a max. The point is what the inputs do: at batch 64 and 4k context, the 8B model's KV cache
(`64 · 4096 · 128 KiB = 34 GB`) is larger than its weights (16 GB), so the step is memory-bound however many FLOPs the
GPU has. Long-context serving is bound by the cache, which is why cache size per token (GQA, MLA, FP8 KV) is a design
target. With 4-bit weights the short-context, large-batch case crosses into compute-bound.

#### What the model ignores

Attention FLOPs (small next to `2N` per token for short contexts), kernel launch overheads (large at small batch,
which CUDA Graphs fix), and the fact that real kernels reach 70 to 90% of peak bandwidth. For planning it is accurate
to within a factor of 1.5, which is what an estimate needs.

**Interview focus:** which term dominates, and what moves each one.
