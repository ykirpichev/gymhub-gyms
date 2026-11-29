# Accumulator registers of a wgmma

A Hopper warpgroup issues `wgmma` with shape `m64 n256 k16` and an FP32 accumulator. The accumulator's elements are
spread evenly over the warpgroup's threads, one per 32-bit register. How many registers does it take in each thread?
