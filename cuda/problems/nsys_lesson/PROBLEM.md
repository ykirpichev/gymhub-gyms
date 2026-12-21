# Lesson: profilers in your worker's container

The earlier profiling tracks explain what the numbers mean. This track is about getting them on your own machine and
turning them into a decision. Everything here runs in the same Docker image your GymHub worker uses, so what you learn
is what you can do on the GPU you already connected.

##### Three tools, three questions

| Tool | Question it answers | Overhead | Needs GPU counters? |
|---|---|---|---|
| **Nsight Systems** (`nsys`) | Where does the time of one step go: CPU, copies, kernels, gaps? | low (a few %) | no, for CUDA and NVTX tracing |
| **Nsight Compute** (`ncu`) | Why is *this one kernel* slow? | high: replays the kernel many times | yes |
| **PyTorch profiler** (`torch.profiler`) | Which PyTorch operator launched which kernels, and how long did each take? | low to medium | no |

Always go in that order: the timeline first, to find the part worth looking at, then one kernel in detail. Running
`ncu` on a whole training step profiles thousands of kernels and takes forever.

```mermaid
flowchart LR
  A[Time the step] --> B[nsys or torch.profiler: where does the time go?]
  B -->|GPU idle, copies, sync| C[Fix the host side: pinned memory, prefetch, fewer syncs, CUDA Graphs]
  B -->|one kernel dominates| D[ncu on that kernel: why is it slow?]
  D --> E[Fix it, measure again]
  C --> A
  E --> A
```

##### Which tools are in which image

Your worker runs one of the GymHub images (`ghcr.io/ykirpichev/gymhub/worker:<flavor>`):

- **`cuda` and `cuda12`** are built on NVIDIA's CUDA *devel* images. Those normally carry Nsight Compute at
  `/usr/local/cuda/bin/ncu`; check with `ncu --version`. **Nsight Systems is not included.** Install its command-line
  version in a throwaway container from NVIDIA's developer-tools package repository (package `nsight-systems-cli`;
  see the Nsight Systems installation guide), or run `nsys` on the host and profile the container's process from
  there.
- **`l4t-r36`** (Jetson): JetPack installs both tools on the *host*, under `/opt/nvidia/`. Mount that folder
  read-only into a profiling container (`-v /opt/nvidia:/opt/nvidia:ro`) and call the binaries by their full path.
- **`cpu`**: nothing to profile on a GPU; `torch.profiler` still works for CPU operators.
- **`torch.profiler`** ships with PyTorch, so it is in every GPU image.

##### Start a profiling container

Do not profile inside the running worker: it is grading other runs, and it runs as an unprivileged user. Start a
second, short-lived container from the same image, with a shell instead of the worker program:

```bash
docker run --rm -it --gpus all --user root --cap-add SYS_ADMIN \
  --entrypoint bash -v "$PWD":/work -w /work \
  ghcr.io/ykirpichev/gymhub/worker:cuda
```

- `--gpus all` gives it the GPU, as for the worker.
- `--user root --cap-add SYS_ADMIN` lets Nsight Compute read the GPU's performance counters inside a container. It
  is needed only for `ncu` (and for `nsys`'s optional GPU metrics). Leave both out for `nsys` CUDA tracing and
  `torch.profiler`.
- `-v "$PWD":/work` puts your current folder in the container, so the reports you write land on the host, where the
  Nsight desktop apps can open them.

If `ncu` stops with `ERR_NVGPUCTRPERM`, the driver restricts the counters to administrators. Either keep the
`SYS_ADMIN` flags above, or have the machine's owner allow counters for everyone once, on the host:

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u && sudo reboot
```

The second way is also what the board's **Profile the bench with Nsight Compute** box needs: that profile runs inside
the worker itself, which has no extra capabilities.

##### Mark your code with NVTX ranges

A timeline of 20,000 kernels is unreadable until you name the parts. NVTX ranges are named intervals that appear as a
row in the timeline and as a table in the summary:

```python
import torch

for step, (x, y) in enumerate(loader):
    torch.cuda.nvtx.range_push("train_step")
    torch.cuda.nvtx.range_push("next_batch")
    x, y = x.cuda(), y.cuda()
    torch.cuda.nvtx.range_pop()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    opt.zero_grad()
    torch.cuda.nvtx.range_pop()
```

In CUDA C++ use `nvtxRangePushA("name")` and `nvtxRangePop()` from `<nvtx3/nvToolsExt.h>`.

##### Record a timeline

```bash
nsys profile -t cuda,nvtx,osrt -o /work/step --force-overwrite true python train.py
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum /work/step.nsys-rep
```

`-t cuda,nvtx,osrt` traces CUDA API calls and GPU work, your NVTX ranges, and OS runtime calls (where the CPU blocks
in `read`, `poll`, locks). To skip start-up, wrap the steps you care about in `torch.cuda.profiler.start()` and
`stop()` and add `--capture-range=cudaProfilerApi`. Copy `step.nsys-rep` to a computer with the Nsight Systems desktop
app to see the timeline itself.

##### Reading the summary tables

`nsys stats` prints one table per report. The ones you will use most:

| Report | One row per | Read it for |
|---|---|---|
| `nvtx_sum` | NVTX range name | the wall time of a step and of its parts |
| `cuda_gpu_kern_sum` | kernel name | which kernels hold the GPU time; how many launches |
| `cuda_gpu_mem_time_sum` / `cuda_gpu_mem_size_sum` | copy direction | time and bytes of host-device copies |
| `cuda_api_sum` | CUDA API function | where the **CPU** waits: long `cudaStreamSynchronize`, `cudaMemcpy*` or `cudaDeviceSynchronize` calls |

Calculate two totals from the timeline. **GPU busy** is the kernel time plus copy time (counting overlapping work once).
**Step time** comes from your NVTX range. If GPU busy is far below step time, the GPU is waiting for the host, and no
kernel optimization will help until you fix that.

##### The timeline's usual suspects

| What you see | What it means | Usual fix |
|---|---|---|
| Gaps between kernels while a CPU thread is busy | the host prepares data or launches too slowly | more data-loader workers, prefetch, CUDA Graphs or `torch.compile` for launch-bound steps |
| A long Host-to-Device copy, then compute, never overlapped | copies from pageable memory are synchronous | `pin_memory=True`, `non_blocking=True`, copy on a side stream |
| `cudaStreamSynchronize` or a tiny Device-to-Host copy every step | something reads a GPU value on the CPU (`.item()`, `.cpu()`, `print(tensor)`) | keep values on the GPU; read them every N steps |
| Thousands of kernels of a few microseconds | launch overhead dominates | fuse (`torch.compile`), batch, or capture a CUDA Graph |
| One kernel holds most of the GPU time | that kernel is the target | profile it with `ncu` (next lesson) |
