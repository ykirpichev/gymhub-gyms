# Reading a gradient check

You check a hand-written backward pass in **float64** with central differences and `h = 1e-5`. On three random
coordinates the relative errors are `3e-9`, `2e-8` and `0.41`. The third coordinate is an input that sits exactly at
0 and feeds a ReLU. What is the right conclusion?
