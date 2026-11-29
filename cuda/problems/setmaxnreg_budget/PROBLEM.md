# The setmaxnreg budget

A Hopper GEMM block has 384 threads: one producer warpgroup and two consumer warpgroups (128 threads each). It is
compiled for 168 registers per thread. The producer lowers its threads to 40 registers. To what number of registers
can each consumer thread be raised so that the block uses exactly the registers it was given at launch?
