#### Idea
Divide by the scale, snap to the 8-entry grid, multiply back. The two schemes differ only in how the scale is chosen:
exactly `amax / 6` (so the largest value is represented exactly) or a power of two.

#### What the tests show
- **Outliers** (the ninth test): one value of 24 forces scale 4, and everything smaller than 1 becomes 0. This is why
  blocks are small (16 or 32 values) and why a per-tensor scale alone is useless at 4 bits.
- **Power-of-two scales** waste range or saturate: with `amax = 10` the grid tops out at 12, with `amax = 7` it tops
  out at 6. On average MXFP4 uses its 15 levels less well than NVFP4, whose FP8 scale tracks `amax` closely.
- **Ties**: round-half-to-even on the 4-bit code, as in IEEE arithmetic, keeps rounding unbiased.

#### On hardware
Blackwell's Tensor Cores take the FP4 operands and the per-block scales and multiply the scales in as part of the MMA,
so the kernel never materializes a dequantized tile. Quantization itself (this exercise) is done when weights are
prepared, or in the epilogue of the previous layer for activations.

#### Pitfalls
- Computing `e` with `math.log2` and `floor`: floating-point error at exact powers of two picks the wrong scale.
- Rounding ties away from zero: 2.5 would become 3 and bias the block upward.
