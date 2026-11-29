# Registers for full occupancy

An SM has 65,536 registers and can hold at most 64 warps. You declare a kernel with
`__launch_bounds__(1024, 2)`: blocks of up to 1024 threads, and at least 2 blocks resident per SM. What is the largest
number of registers per thread the compiler may use to honour it?
