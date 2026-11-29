#### Idea
Count per block and per K step, then multiply. The ratios simplify to `1/BN + 1/BM` for global loads and
`1/TN + 1/TM` for shared loads; `BK` cancels out of both.

#### Reading the numbers
- The block tile sets global traffic. Going from 32 × 32 to 128 × 128 cuts it by 4; beyond that the kernel is already
  far from memory-bound and the limit becomes shared memory size.
- `BK` does not change the ratios. It trades shared memory against the number of barriers and of loop iterations: a
  larger `BK` means fewer, longer steps.
- The register tile sets shared-memory traffic, which is what limits a kernel once global traffic is under control.
- Tensor Cores change the last row of the table, not the first two: the logistics stay the same.

#### Pitfalls
- Forgetting that A's tile is `BM × BK` and B's is `BK × BN`: with rectangular tiles they differ.
