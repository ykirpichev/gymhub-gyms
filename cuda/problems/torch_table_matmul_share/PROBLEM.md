# Read a PyTorch profiler table

An inference loop ran 20 iterations under `torch.profiler`. Its table, sorted by Self CUDA time and trimmed (numbers
illustrative):

```text
---------------------------  ----------  ----------  ----------  ----------  ----------
                       Name    Self CPU   CPU total   Self CUDA  CUDA total  # of Calls
---------------------------  ----------  ----------  ----------  ----------  ----------
                aten::addmm     9.600ms    14.100ms    41.200ms    41.200ms         480
                 aten::gelu     1.900ms     2.600ms     9.800ms     9.800ms         160
                  aten::mul     4.800ms     6.900ms     6.100ms     6.100ms         960
                  aten::add     4.100ms     5.900ms     5.400ms     5.400ms         800
    aten::native_layer_norm     2.200ms     3.400ms     4.600ms     4.600ms         320
              aten::_softmax   900.000us     1.300ms     2.900ms     2.900ms         160
               aten::argmax   300.000us   500.000us     1.400ms     1.400ms          20
                aten::copy_   400.000us   149.600ms   100.000us   100.000us          20
 aten::_local_scalar_dense   200.000us   149.900ms     0.000us   100.000us          20
            cudaMemcpyAsync   148.900ms   148.900ms     0.000us     0.000us          20
           cudaLaunchKernel    21.700ms    21.700ms     0.000us     0.000us       3,840
---------------------------  ----------  ----------  ----------  ----------  ----------
Self CPU time total: 236.400ms
Self CUDA time total: 71.500ms
```

What percentage of the GPU time went to the matrix multiplies (`aten::addmm`)? Answer in percent.
