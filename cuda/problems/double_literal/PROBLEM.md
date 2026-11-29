# The slow line

A kernel's inner loop is `y[i] = 0.5 * x[i] + 1.0;` with `float* x` and `float* y`. It runs well below the roofline on a
consumer GPU, and the SASS of the loop shows `LDG`, `F2F`, `DFMA`, `F2F`, `STG`. What is the problem?
