#### Idea
A roofline point is two coordinates: arithmetic intensity (x) and achieved FLOP/s (y). The roof above it is the lower
of the compute peak and the bandwidth times the intensity. The percentage of the roof is the honest "how good is this
kernel" number: 86% of the memory roof is excellent for a reduction, 6% of the compute roof is a naive GEMM with most
of its speed still on the table.

#### Where the counters come from
The `smsp__sass_thread_inst_executed_op_*` counters count operations per thread, so a warp instruction executed by
32 active lanes counts 32. FMA counts twice because it is a multiply and an add. Tensor Core work is counted by other
counters (`sm__inst_executed_pipe_tensor...`); this exercise is the FP32 roofline, the one Nsight Compute's chart draws
for FP32 kernels.

#### Pitfalls
- Using L2 or L1 bytes instead of DRAM bytes: that is a different (hierarchical) roofline.
- Forgetting writes: a kernel that writes as much as it reads has half the intensity you think.
- Comparing against the ridge point the wrong way: low intensity means the **memory** roof is the lower one.
