# What would you fix first?

Still the same run: steps take 28.25 ms; kernels 8.24 ms per step; Host-to-Device copies 7.72 ms per step at 5 GB/s;
the `next_batch` range (taking the next batch from the data loader and copying it to the GPU) takes 11.9 ms per step,
and during it the timeline shows the GPU idle except for the copy. The data loader runs in the main process
(`num_workers=0`).

Which change should come first?
