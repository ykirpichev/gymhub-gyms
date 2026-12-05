# Lesson: how to run a kernel project

The first capstone walked through one kernel's versions. These three projects are yours to run, on a real GPU, the
way such work is done in a performance team: a **bound** that says what is possible, a **baseline** that says what
already exists, a **ladder** of versions that each remove one named bottleneck, and a **report** that someone else
can check. The kernels are the three that sit in every transformer layer.

### The method

1. **Write the bound first.** Memory-bound kernels: bytes that must move, divided by the copy bandwidth you measured
   on this GPU. Compute-bound kernels: FLOPs divided by the peak rate for the data type. The CUDA kernels lab prints both for
   every benchmark.
2. **Pick honest baselines.** The PyTorch operator with the same data type and precision settings, and, where the
   kernel is mostly matrix products, the cuBLAS-based formulation.
3. **Get a correct version** that is as simple as possible, and keep it. Every later version is tested against it.
4. **Climb one rung at a time.** Before each change, say which bottleneck it removes and what speedup the bound
   allows. After it, measure. A change that does not move the number is information about your model of the kernel.
5. **Stop at the bound or at the baseline plus a margin**, and write down what the remaining gap is made of.

### Benchmarking against PyTorch and cuBLAS without fooling yourself

- **Same work.** Same shapes, same data type, same precision mode. PyTorch runs FP32 `matmul` without TF32 by
  default (`torch.backends.cuda.matmul.allow_tf32` is `False`); convolutions do use TF32 by default. An FP16 kernel
  compared with an FP32 baseline measures the data type, not your kernel: report it against the FP16 baseline too.
- **Synchronize.** `torch.cuda.synchronize()` before starting and before stopping the clock, or use
  `torch.utils.benchmark.Timer`, which synchronizes and warms up for you.
- **Warm up.** The first calls pay for allocation, plan selection inside cuBLAS and cuDNN, and (for Triton) the
  compilation.
- **Exclude what is not the kernel.** Preallocate outputs; do not time `.to(device)` or `.cpu()`.
- **Report medians of many runs**, with the input size, the GPU, and the driver and library versions.
- **Check the output of the fast version** on the benchmark input, not only on the small tests. Fast and wrong is the
  usual result of a late optimization.

### Project 1: fused softmax

`Y[r, :] = softmax(X[r, :])` for a `rows × cols` FP32 matrix.

**Bound.** Every element must be read once and written once: 8 bytes per element.

**Why it is not trivial.** The textbook form makes three passes over a row (maximum, sum of exponentials, normalized
write), which is 16 bytes per element when each pass reads global memory. Later passes over a short row are usually
served by the caches, so the penalty is less than 2×, but it is never free, and it grows with the row.

| Version | Change | What it removes |
|---|---|---|
| v0 | `torch.softmax(X, dim=1)` | the baseline |
| v1 | one block per row; block-wide reductions through shared memory | correct and parallel |
| v2 | warp shuffles for the reductions, one barrier | barrier stalls |
| v3 | stage the row in shared memory (or registers) once; all passes read the staged copy | two of the three global reads |
| v4 | maximum and sum in **one** pass with the online update | one pass over the staged row |
| v5 | `float4` loads and stores; several rows per block when rows are short | instruction count, idle threads |

The online update of v4 is the same recurrence as in flash attention: keep `(m, l)`; for a new value `s`, `m' =
max(m, s)` and `l' = l · exp(m − m') + exp(s − m')`. Two partial states merge the same way, which is what lets every
thread scan its own slice and a warp reduction combine them.

**Target.** At least 70% of the copy bandwidth at 8 bytes per element on a `4096 × 4096` input, and faster than v0.

### Project 2: LayerNorm

`Y[r, :] = (X[r, :] − mean) / sqrt(var + eps) · gamma + beta`, with the mean and the (biased) variance of each row.

**Bound.** 8 bytes per element again: `gamma` and `beta` are `cols` long and shared by every row, so they stay in
cache.

**The trap is numerical, not structural.** The one-pass formula `var = E[x²] − mean²` subtracts two large, nearly
equal numbers. With a row whose mean is 1000 and whose standard deviation is 0.01, `x²` is about 10⁶, where FP32
resolves steps of 0.06, and the true variance is 10⁻⁴: the result is noise, possibly negative, and `sqrt` returns
NaN. Activations with a large common offset are not exotic. The safe forms:

- **two passes over a staged row**: the mean, then `Σ (x − mean)²`. With the row in shared memory the second pass
  costs no global traffic;
- **Welford's update** or a merge of `(count, mean, M2)` states, which is one pass and stable, at the price of a
  division per step;
- **shift by a pilot value** (the row's first element) before squaring: cheap and usually enough.

| Version | Change | What it removes |
|---|---|---|
| v0 | `torch.nn.functional.layer_norm` | the baseline |
| v1 | one block per row, two block-wide reductions, then the write | correct and parallel |
| v2 | stage the row; mean and centered sum of squares from the staged copy | repeated global reads |
| v3 | warp-shuffle reductions; `rsqrtf` once per row; multiply instead of dividing per element | barriers and slow arithmetic |
| v4 | `float4` loads and stores; several short rows per block | instruction count |
| v5 | FP16 input and output with FP32 statistics | half of the bytes |

**Target.** At least 70% of the copy bandwidth on `4096 × 4096`, faster than v0, and correct on a row with mean 1000
and standard deviation 0.01.

### Project 3: FlashAttention

`O = softmax(Q Kᵀ / sqrt(d)) V`, causal, for many heads.

**Bound.** This one is compute-bound: `4 T² d` FLOPs per head without a mask, half of that with a causal mask,
divided by the Tensor Core rate for the data type. The traffic is tiny by comparison: `4 T d` elements per head.

**Baselines.** Two, because they fail differently. The *materialized* form (`torch.bmm`, `softmax`, `torch.bmm`) is
two cuBLAS GEMMs with a `T × T` matrix written to memory between them: fast FLOPs, quadratic memory traffic. And
`torch.nn.functional.scaled_dot_product_attention`, which is what you are really competing with.

| Version | Change | What it removes |
|---|---|---|
| v0 | materialized scores with two batched GEMMs | the baseline, and the reference for correctness |
| v1 | one thread or warp per query row, online softmax over the keys | the `T × T` matrix |
| v2 | query tiles × key tiles in shared memory, FP32 | global reloads of `K` and `V`: now compute-bound |
| v3 | causal: stop at the diagonal tile, mask only inside it, longest query tiles first | half of the FLOPs |
| v4 | FP16 operands on Tensor Cores, softmax state in FP32 | the FP32 FLOP ceiling |
| v5 | rescale the accumulator only when a row's maximum changed; `P V` on Tensor Cores | the scalar half of the work |
| v6 | staged tiles shared by several warps; on Hopper, TMA, `wgmma` and warp specialization | the remaining memory stalls |

The tile size is a real trade-off in v3: large tiles feed the Tensor Cores better, but every diagonal tile computes
scores that the mask throws away. One of the exercises below counts that waste.

**Target.** Beat the materialized baseline in FP32 on `16 × 2048 × 64`; then, in FP16, reach at least a third of the
speed of `scaled_dot_product_attention` on FP16 tensors. Getting closer than that is the work of the last two rungs.

### The report

Write one page per project. A reviewer should be able to rerun it.

| Section | Contents |
|---|---|
| Setup | GPU, driver, CUDA and PyTorch versions; input shapes and data types; how time was measured |
| Bound | bytes or FLOPs, the measured copy bandwidth or peak rate, and the resulting best time |
| Results | one row per version: time, share of the bound, speedup over the baseline |
| Evidence | for the final version, the top stall reason and the sectors per request from Nsight Compute |
| Gap | what separates the final version from the bound, and what you would try next |

### Where to go next
- **In the lab:** the CUDA kernels lab has a track beside this one, "Capstone projects: softmax, LayerNorm, FlashAttention": [Attention](#/gym/gpu/attention), [Causal flash attention](#/gym/gpu/causal_attention), [FP16 causal attention on Tensor Cores](#/gym/gpu/attention_fp16).
- The three project checklists at the end of this track link each rung to its CUDA kernels lab exercise.
- The toolchain and library deep dives have the tools you will need on the last rungs: `mma.sync` with a known
  register layout, and the cuBLAS calls that make up the baselines.
