# Where does the CPU time go?

Same table as the previous exercise. `cudaMemcpyAsync` has 148.9 ms of Self CPU time in 20 calls, under
`aten::_local_scalar_dense` and `aten::copy_`. Each call copies 8 bytes to the host. What is happening?
