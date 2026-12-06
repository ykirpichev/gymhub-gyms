# Lesson: one kernel under Nsight Compute

Nsight Systems told you which kernel matters. Nsight Compute tells you why it is slow. It runs the kernel once per
group of hardware counters it needs, restoring memory in between, so a full report can take a hundred replays: profile
**one** launch of **one** kernel.

##### Run it

In the profiling container from the previous lesson (with `--user root --cap-add SYS_ADMIN`, or on a host that allows
counters for everyone):

```bash
ncu --set full -k regex:row_sums --launch-skip 2 --launch-count 1 -o /work/row_sums python bench.py
ncu --import /work/row_sums.ncu-rep --page details          # every section as text
ncu --import /work/row_sums.ncu-rep --page raw --csv        # every metric, for scripts
```

- `-k regex:row_sums` keeps kernels whose name matches; `--launch-skip 2` skips the warm-up launches (the first call
  pays for compilation and cold caches); `--launch-count 1` stops after one.
- `--set full` collects every section, including the source counters and the roofline chart. `--set basic` (the
  default) is much faster and has Speed of Light, launch statistics and occupancy.
- `--nvtx --nvtx-include "region/"` profiles only kernels launched inside an NVTX range, which is how the board's
  **Profile the bench** box keeps PyTorch's own kernels out of your report.
- Compile with `nvcc -lineinfo` and the *Source* page shows counters next to your CUDA lines.

In the CUDA kernels lab, `gpu-gym bench <exercise> --profile` (or the board's **Profile the bench with Nsight Compute**
box) does all of this for one call of your solution and prints a short summary: grid and block, registers, achieved
occupancy, SM and memory busy, L2 bandwidth, and the main warp stall.

##### Read the sections in this order

1. **GPU Speed Of Light Throughput.** *Memory Throughput* and *Compute (SM) Throughput*, each as a percentage of the
   hardware's peak. One of them near 80-90%: the kernel is bound by it, and you are done unless you can do less of
   that work. **Both low**: the kernel is latency-bound or starved, which is the case the rest of the report explains.
2. **Launch Statistics.** Grid size, block size, registers per thread, *Waves Per SM*. A grid smaller than the number
   of SMs, or a fraction of a wave, means most of the GPU has nothing to do; ncu says so in a warning under the
   section.
3. **Occupancy.** Theoretical occupancy (what the launch and its resources allow) and achieved occupancy (what really
   ran). Achieved far below theoretical: too few blocks, or an unbalanced tail.
4. **Memory Workload Analysis.** Bytes at each level, hit rates, and the ratio of **sectors to requests** for global
   loads. A warp reading 32 consecutive floats asks for 128 bytes: 4 sectors of 32 bytes. 32 sectors per request means
   every lane hit a different sector.
5. **Warp State Statistics.** Why warps were not issuing: *long scoreboard* is waiting for global memory, *barrier* is
   waiting at `__syncthreads()`, *short scoreboard* is shared memory or special math.
6. **Roofline chart** (in `--set full`). Your kernel as a dot: arithmetic intensity on the x axis, achieved FLOP/s on
   the y axis, under the memory and compute roofs.

The two numbers to compute yourself, from the raw page:

```text
sectors per request = l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
FP32 FLOPs          = smsp__sass_thread_inst_executed_op_fadd_pred_on.sum
                    + smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
                    + 2 * smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
DRAM bytes          = dram__bytes_read.sum + dram__bytes_write.sum
```

```widget
roofline gpu=h100 precision=fp32 kernel=vecadd
```

##### Then fix it in the lab

The CUDA kernels lab has an exercise built for this lesson: [Profile and fix: row sums](#/gym/gpu/profile_row_sums).
Its starter is correct and slow. Profile it, decide what the report says, fix it, and its test passes only once your
kernel is within 2x of `torch.sum` on your own GPU.
