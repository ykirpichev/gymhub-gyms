# Loads per multiply-add

A GEMM thread owns an 8 × 8 tile of C in registers. For each `k` it loads 8 values of A and 8 values of B from shared
memory and performs all 64 multiply-adds. How many shared-memory loads does it issue per multiply-add?
