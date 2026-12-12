# Hidden synchronizations

A profiler shows a gap in an otherwise asynchronous CUDA training loop. Which lines require Python to read a GPU result before continuing? Assume `loss` is a scalar CUDA tensor, `total` a Python float, and ordinary tensor-only forward, loss and SGD operations without callbacks. **Select all that apply.**
