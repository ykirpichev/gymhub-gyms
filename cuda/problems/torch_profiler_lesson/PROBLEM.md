# Lesson: the PyTorch profiler

Most GPU time in practice is spent in PyTorch programs, and the profiler built into PyTorch connects each kernel to
the Python operator that launched it. It needs no performance counters and runs in every GPU worker image as it is.

##### Record a few steps

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=2, active=3),   # skip 1 step, warm up 2, record 3
    record_shapes=True,
) as prof:
    for step in range(6):
        with record_function("forward"):
            out = model(x)
        loss = out.float().pow(2).mean()
        loss.backward()
        prof.step()

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
prof.export_chrome_trace("/work/trace.json")
```

- `schedule` keeps start-up out of the numbers: the first steps pay for allocation, cuDNN's algorithm search and
  compilation.
- `record_function("name")` adds your own named range, like NVTX.
- Newer PyTorch releases also accept the device-neutral names (`self_device_time_total`) and may label the columns
  *Self Device* instead of *Self CUDA*.
- Open `trace.json` in [Perfetto](https://ui.perfetto.dev) (or `chrome://tracing`): one row per CPU thread, one per
  GPU stream, with arrows from each launch to its kernel.

##### Reading the table

| Column | Meaning |
|---|---|
| Self CPU | CPU time inside this operator, not counting the operators it called |
| CPU total | CPU time including its children |
| Self CUDA | GPU time of the kernels this operator launched itself |
| # of Calls | how many times it ran in the recorded steps |

Rows named `cuda...` (`cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaStreamSynchronize`) are CUDA runtime calls: CPU
time, which is where the **CPU** waits or pays launch overhead.

##### The three patterns to recognize

- **A hidden sync.** A large *Self CPU* on `cudaMemcpyAsync` or `cudaStreamSynchronize`, called once per step, under
  `aten::item` or `aten::_local_scalar_dense`. Something reads a GPU value on the CPU (`loss.item()`, `.cpu()`,
  `if tensor > 0:`), so the CPU waits for all queued kernels. The copy itself is a few bytes.
- **Launch-bound.** Thousands of calls to small elementwise operators (`aten::add`, `aten::mul`), CPU total far above
  CUDA total, and `cudaLaunchKernel` at 5-10 µs per call. Fuse with `torch.compile`, or capture a CUDA Graph.
- **One heavy operator.** `aten::mm`, `aten::addmm`, convolutions or attention with most of the *Self CUDA* time.
  Check its shapes (`record_shapes=True`, then `key_averages(group_by_input_shape=True)`) and its dtype: an FP32 matmul
  that could run in BF16 on Tensor Cores is the most common easy win.
