# When launches are the bottleneck

One decode step of a small model launches 400 kernels, one after another on one stream. Each kernel runs for 5 µs on
the GPU, and each launch call takes 10 µs of CPU time; a kernel cannot start before its launch call has returned. With
a CUDA Graph, the whole step is submitted by one call that takes 50 µs, after which the 400 kernels run back to back.

By what factor does the graph speed up the step?
