# Read an Nsight Compute report

This is a trimmed `--page details` report for the starter of the lab's row-sum exercise: one thread per row, each
thread looping along its row. The input is 1024 rows of 32,768 floats; the GPU has 132 SMs. The numbers are
illustrative, shaped like a real report.

```text
  row_sums_kernel(const float *, float *, int, int) (4, 1, 1)x(256, 1, 1), Context 1, Stream 7
    Section: GPU Speed Of Light Throughput
    ----------------------- ------------- ------------
    Metric Name               Metric Unit Metric Value
    ----------------------- ------------- ------------
    Duration                      msecond         3.10
    Memory Throughput                   %         2.10
    DRAM Throughput                     %         1.29
    Compute (SM) Throughput             %         0.61
    ----------------------- ------------- ------------
    Section: Launch Statistics
    Block Size                                       256
    Grid Size                                          4
    Registers Per Thread             register/thread  28
    Threads                                  thread 1,024
    Waves Per SM                                    0.00
    WRN   The grid for this launch is configured to execute only 4 blocks, which is less than the 132
          multiprocessors used. This can underutilize some multiprocessors.
    Section: Occupancy
    Theoretical Occupancy                 %       100
    Achieved Occupancy                    %     12.48
    Section: Memory Workload Analysis (raw metrics)
    l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum          1,048,576
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum          33,554,432
    L1/TEX Hit Rate                       %     87.50
    dram__bytes_read.sum                  byte  134,217,728
```

Fill in the blanks.
