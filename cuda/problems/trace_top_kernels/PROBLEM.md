# Top kernels from a trace

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

`prof.export_chrome_trace()` writes a JSON trace. Its `"traceEvents"` list holds dicts; the ones that matter here look
like `{"ph": "X", "cat": "kernel", "name": "...", "ts": 1234.5, "dur": 12.0}` (times in microseconds). Other entries
have other categories (`"cpu_op"`, `"cuda_runtime"`, `"gpu_memcpy"`, ...) or another phase (`"ph": "i"`, `"f"`, ...),
and some have no `"dur"` at all.

Given `events` (that list) and `k`, return the top `k` kernels as `[name, count, total_us]`: only events with
`"ph" == "X"` and `"cat" == "kernel"`, grouped by name, sorted by total duration descending, ties by name ascending.
Return fewer than `k` when there are fewer kernels.

Example:
`solve([{"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0, "dur": 30.0}, {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 40.0}, {"ph": "X", "cat": "kernel", "name": "relu", "ts": 31, "dur": 5.0}, {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 40, "dur": 30.0}], 1)`
→ `[["gemm", 2, 60.0]]`.
