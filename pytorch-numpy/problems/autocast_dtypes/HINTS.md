## Hint 1

Autocast lowers the precision of operations that are fast on Tensor Cores and keeps operations that need range or careful summation in FP32. Everything else follows its inputs.
