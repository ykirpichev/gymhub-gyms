# Lesson: tiles and tl.dot

A matmul `C = A @ B` with `A` of shape `M × K` and `B` of shape `K × N` is the one kernel where arithmetic, not memory,
can be the limit: it does `2MNK` FLOPs on `2(MK + KN + MN)` bytes. Reaching that limit means reusing every loaded
value many times, which is what tiling does.

## One program per output tile

Each program computes a `BM × BN` tile of `C`. It walks `K` in steps of `BK`, loading a `BM × BK` tile of `A` and a
`BK × BN` tile of `B`, multiplying them with `tl.dot` and adding into an accumulator that stays in registers:

```python
@triton.jit
def matmul_kernel(a, b, c, M, N, K, sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_t = tl.load(a + rm[:, None] * sam + (k + rk)[None, :] * sak,
                      mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.0)
        b_t = tl.load(b + (k + rk)[:, None] * sbk + rn[None, :] * sbn,
                      mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a_t, b_t)
    tl.store(c + rm[:, None] * scm + rn[None, :] * scn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
```

Every element of `A` loaded into a tile is used `BN` times and every element of `B` `BM` times, so the bytes per FLOP
fall as the tiles grow. The padding with `other=0.0` is what makes ragged `K` correct: zeros add nothing to the dot.

```widget
tiling n=12 tile=32 bytes=4
```

## Precision

`tl.dot` maps to Tensor Core instructions. For FP16 and BF16 inputs it accumulates in FP32. For FP32 inputs the default
on recent GPUs is TF32 (10 mantissa bits), which is fast but only accurate to about `1e-3` relative error. The
`input_precision` argument chooses: `"tf32"`, `"tf32x3"` (three TF32 products, close to FP32), or `"ieee"` (true FP32,
much slower). Older Triton versions spell this `allow_tf32=`. Exercises that compare against an FP32 reference with a
tight tolerance need `"ieee"` or `"tf32x3"`.

`tl.dot` needs every tile dimension to be at least 16.

## Ordering the tiles for L2

Programs that run at the same time should share inputs, so the tiles of `A` and `B` they load are still in L2. Launching
tiles row by row means a whole row of `C` tiles reads one stripe of `A` but every stripe of `B`. **Grouped ordering**
launches tiles in groups of `GROUP_M` rows, column by column within the group, so a wave of programs touches a few
stripes of each. The official matmul tutorial computes `pid_m, pid_n` from a 1D `pid` this way; it often gains 10% or
more on large matrices.

## Tuning

Tile sizes, `num_warps` and `num_stages` (how many K-steps of loads are in flight, software pipelining) depend on the
GPU and the shape. `@triton.autotune(configs=[triton.Config({...}, num_warps=..., num_stages=...)], key=["M", "N", "K"])`
benchmarks a list of configurations the first time a shape is seen and caches the winner. Typical FP16 configurations
are `128 × 128 × 32` or `128 × 256 × 64` with 4 or 8 warps and 3 or 4 stages.

## The epilogue

Whatever happens to `C` after the dot, while the accumulator is still in registers, is free: add a bias, apply an
activation, scale by a per-channel factor, cast to FP16. That is the **epilogue**, and fusing it saves a full read and
write of `C`. Dequantization goes the other way: load int8 weights and convert them to FP16 inside the K loop, so the
weights cross memory at one byte each.

## Against torch.compile

For a plain matmul, `torch.compile` calls cuBLAS or a tuned template, so matching it is already good. Your kernel wins
where it does something the library call cannot: a fused epilogue, an unusual dtype mix, or a grouped matmul over
experts of different sizes in one launch.

## Exercises in this track

[Matrix multiply](#/gym/triton/matmul), [FP16 matmul on Tensor Cores](#/gym/triton/gemm_fp16),
[Int8 weight matvec](#/gym/triton/int8_matvec), [FP16 linear layer with a fused epilogue](#/gym/triton/linear_fp16)
and [MoE grouped matmul](#/gym/triton/moe_matmul). The CUDA course's
GEMM deep dive ([lesson](#/gym/cuda/gemm_lesson)) shows what `tl.dot` compiles to.

## Further reading

- [Triton tutorials: matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html),
  with grouped ordering and autotuning, and
  [grouped GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html).
- Simon Boehm, [How to optimize a CUDA matmul kernel for cuBLAS-like performance](https://siboehm.com/articles/22/CUDA-MMM),
  the same tiling ideas written by hand in CUDA.
- [`triton.language.dot`](https://triton-lang.org/main/python-api/generated/triton.language.dot.html), its precision
  options and shape rules.
