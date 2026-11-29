# Why the variance came out negative

A one-pass FP32 LayerNorm computes `var = sum(x * x) / n - mean * mean`. It passes every random test and produces NaN
on a production tensor whose rows have a mean near 1000 and a standard deviation near 0.01. What is the cause, and the
fix that keeps one read of global memory?
