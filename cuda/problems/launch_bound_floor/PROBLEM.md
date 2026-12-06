# The launch-bound floor

A small model's inference step launches 2,400 kernels, one after another on one stream. `cuda_gpu_kern_sum` says they
average 2.5 µs each on the GPU. `cuda_api_sum` says `cudaLaunchKernel` takes 6.0 µs of CPU time per call on
average, and the CPU does nothing else during the step.

What is the shortest the step can take, in milliseconds?
