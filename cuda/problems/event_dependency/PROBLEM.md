# Wait for another stream without blocking

Stream `a` copies an input to the GPU. A kernel in stream `b` needs that input. The host must keep enqueuing other
work and may not block. What do you enqueue before the kernel?
