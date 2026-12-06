# Read a step summary: GPU busy

A training script ran 50 steps under `nsys profile -t cuda,nvtx,osrt`. These are three of its `nsys stats` tables,
trimmed (the numbers are illustrative, shaped like a real report).

```text
 ** NVTX Range Summary (nvtx_sum):

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)     Max (ns)   Style    Range
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -------  -----------
     70.4    1,412,500,000         50  28,250,000.0  28,104,880.0  27,511,302  31,904,117  PushPop  :train_step
     29.6      595,000,000         50  11,900,000.0  11,842,016.0  11,207,455  14,060,388  PushPop  :next_batch

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

 Time (%)  Total Time (ns)  Instances  Avg (ns)  Name
 --------  ---------------  ---------  --------  ------------------------------------
     41.5      171,000,000      1,800  95,000.0  gemm_tf32_128x128_nn
     27.4      112,800,000      1,200  94,000.0  conv2d_implicit_gemm_fprop
     11.2       46,200,000      1,500  30,800.0  batch_norm_collect_statistics
      9.3       38,400,000      2,400  16,000.0  vectorized_elementwise_kernel<relu>
      5.2       21,600,000        900  24,000.0  reduce_kernel<sum>
      5.3       22,000,000     13,300   1,654.1  (412 other kernel names)

 ** CUDA GPU MemOps Summary (by Time) (cuda_gpu_mem_time_sum):

 Time (%)  Total Time (ns)  Count     Avg (ns)    Operation
 --------  ---------------  -----  -----------  ----------------------------
     99.6      386,000,000    100  3,860,000.0  [CUDA memcpy Host-to-Device]
      0.3        1,150,000     50     23,000.0  [CUDA memcpy Device-to-Host]
      0.1          350,000     50      7,000.0  [CUDA memset]
```

`next_batch` runs inside `train_step`. No two kernels ran at the same time.

What percentage of the `train_step` time were **kernels** running on the GPU? Answer in percent.
