#### Idea
In reduce-scatter, a chunk's partial sum travels round the ring and picks up one GPU's contribution per hop. In step
`s`, GPU `g` forwards the chunk it received in step `s − 1` (chunk `(g − s) % P`), so after `P − 1` hops each chunk
has visited every GPU and its complete sum rests on GPU `(chunk − 1) % P`. All-gather then sends the complete chunks
round the ring once more.

#### Cost
`2 (P − 1)` steps, each moving `N / P` bytes on every link at once: total time about `2 N / B` for link bandwidth `B`,
independent of `P`. A naive "everyone sends everything to GPU 0" takes `P N / B` on one congested link. For small
messages the `2 (P − 1)` latencies dominate instead, and NCCL switches to trees.

#### Pitfalls
- Applying messages while generating them: a GPU would forward a value that already includes this step's addition.
- Off-by-one in the chunk index of the all-gather: the complete chunk of GPU `g` is `g + 1`, not `g`.
