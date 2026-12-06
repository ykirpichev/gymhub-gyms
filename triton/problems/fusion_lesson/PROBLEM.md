# Lesson: fusions torch.compile does not make

`torch.compile` lowers a PyTorch program through **Inductor**, which generates Triton kernels for pointwise operations
and reductions and fuses chains of them into one kernel. For a single softmax or RMSNorm, its kernel is about as good
as a hand-written one. Hand-written Triton wins in a narrower set of places: where you know something about the
computation that the compiler does not exploit, and the result is **fewer bytes moved**.

## Count the bytes

Before writing a fused kernel, count what each version reads and writes. For a residual add followed by RMSNorm in
BF16 (`h = x + r`, then `y = rmsnorm(h)`, and `h` is needed later as the next residual):

| Version | Reads | Writes | Bytes per element |
| ------- | ----- | ------ | ----------------- |
| two kernels | `x`, `r`, then `h` again | `h`, `y` | 10 |
| one fused kernel | `x`, `r` | `h`, `y` | 8 |

The fused kernel keeps `h` in registers between the add and the norm. Whether `torch.compile` makes this fusion depends
on the graph and the version; profiling the compiled code (`TORCH_LOGS=output_code`) shows what it generated.

## Where hand fusion pays

- **Backward passes.** A LayerNorm backward needs per-row statistics and per-column reductions for the weight
  gradient. A hand-written kernel recomputes the normalized input from the saved mean and inverse std, and reduces the
  weight gradient in two stages (partial sums per block of rows, then a small final sum), instead of materializing
  intermediates.
- **Algebra the graph does not see.** The gradient of cross-entropy with respect to the logits is `softmax(z) − onehot(y)`,
  computable from the logits and the saved log-sum-exp in one pass, without forming the softmax as a separate tensor.
- **Dequantize inside the matmul.** Loading int8 or int4 weights and converting them to FP16 inside the K loop moves
  the weights at their stored size. A separate dequantize op writes and rereads them in FP16.
- **Small irregular ops.** A top-2 router (softmax over a few dozen experts, pick two, renormalize, write indices and
  weights) is several small ops in PyTorch, each a launch and a round trip through memory; one kernel per block of
  tokens does it all in registers.

## Recompute instead of store

Memory traffic costs more than arithmetic. A fused kernel that recomputes a cheap value (an activation, a
normalization) rather than saving and reloading it is usually faster, and it saves activation memory too. This is the
same trade flash attention makes.

## Measure fairly

Compare against `torch.compile(mode="max-autotune")` as well as the default, warm up both, and use
`triton.testing.do_bench`, which flushes the L2 cache between runs so that small inputs are not timed from cache. Report
GB/s against the copy peak: if both versions are near it, the remaining difference is noise.

## Exercises in this track

[Residual add + RMSNorm](#/gym/triton/add_rms_norm), [Cross-entropy backward](#/gym/triton/cross_entropy_backward),
[LayerNorm backward](#/gym/triton/layer_norm_backward), [Top-2 MoE router](#/gym/triton/moe_router) and
[Int8-weight matmul (W8A16)](#/gym/triton/w8a16_matmul).

## Further reading

- Ansel et al., [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://doi.org/10.1145/3620665.3640366)
  (ASPLOS 2024), how Inductor generates and fuses Triton kernels.
- [Triton tutorials: layer normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html),
  forward and the two-stage backward.
- The [Liger Kernel](https://github.com/linkedin/Liger-Kernel) repository: fused linear cross-entropy, RMSNorm,
  RoPE and SwiGLU kernels used in production training.
