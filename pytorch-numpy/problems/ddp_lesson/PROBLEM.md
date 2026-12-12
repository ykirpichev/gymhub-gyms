# Data parallel training

**Two workers report their mean losses. Can averaging those numbers give the wrong validation score?**

Data parallelism is the first thing to reach for when one GPU is too slow: every GPU holds a full copy of the model, processes a different slice of each batch, and the GPUs average their gradients before every optimizer step, so all copies stay identical.

#### Processes and ranks

`torchrun --nproc-per-node 8 train.py` starts 8 processes, one per GPU, and gives each its identity in environment variables: `RANK` (0 to `WORLD_SIZE − 1` across all machines), `LOCAL_RANK` (the GPU index on this machine) and `WORLD_SIZE`. Each process calls `torch.distributed.init_process_group("nccl")`, picks its GPU with `torch.cuda.set_device(local_rank)`, builds the model, and wraps it: `model = DDP(model, device_ids=[local_rank])`. Wrapping broadcasts rank 0's parameters to everyone, so all copies start identical.

#### Collectives

| collective | before | after |
|---|---|---|
| broadcast | one rank has `x` | every rank has `x` |
| all-reduce | rank `r` has `x_r` | every rank has $\sum_r x_r$ |
| reduce-scatter | rank `r` has `x_r`, in `p` chunks | rank `r` has chunk `r` of $\sum x$ |
| all-gather | rank `r` has chunk `r` | every rank has all chunks |

An all-reduce is a reduce-scatter followed by an all-gather. NCCL's **ring** algorithm arranges the `p` GPUs in a ring and splits the data into `p` chunks; in each of `2(p − 1)` steps every GPU sends one chunk to its neighbour and receives one. Each GPU sends $2\frac{p-1}{p} N$ bytes for `N` bytes of gradients, almost independent of `p`, which is why the ring scales: the time is about $2\frac{p-1}{p} \cdot N / \text{bandwidth}$ plus a latency term per step.

```mermaid
flowchart LR
  g0["GPU 0"] --> g1["GPU 1"] --> g2["GPU 2"] --> g3["GPU 3"] --> g0
```

*A ring of four GPUs. In every step each GPU sends one chunk to the next and adds (first phase) or copies (second phase) the chunk it receives.*

#### What DDP does during backward

DDP registers a hook on every parameter. Gradients are grouped into **buckets** of about 25 MB, filled in **reverse** order of the model's parameters, because the backward pass produces the last layers' gradients first. As soon as every gradient in a bucket is ready, DDP launches an asynchronous all-reduce for that bucket, so communication for the last layers **overlaps** with the backward computation of the earlier ones. The all-reduce sums; DDP divides by the world size, so each rank ends with the **average** gradient. Then every rank runs the same optimizer step on the same gradients and the copies stay identical.

#### Things that go wrong

- **Gradient accumulation.** To average `k` equal-size micro-batches, clear gradients once. Enclose **both forward and backward** in `with model.no_sync():` for the first `k − 1` micro-batches. Run the last pair outside the context so DDP synchronizes the accumulated gradients. Divide each mean loss by `k` before backward, then take one optimizer step.
- **Same order every epoch.** With `DistributedSampler(shuffle=True)`, call `sampler.set_epoch(epoch)` each epoch.
- **Hangs.** All ranks must call the same collectives in the same order. A rank with one fewer batch, a rank that skips a step after a NaN check the others didn't make, or evaluation through the DDP model on rank 0 only, and the others wait forever.
- **Unused parameters.** If some parameters get no gradient in a step (a branch that wasn't taken), DDP waits for them. `find_unused_parameters=True` handles it at a cost.
- **Batch norm** computes statistics per GPU; `SyncBatchNorm` computes them across GPUs.
- **Effective batch size** is per-GPU batch × number of GPUs × accumulation steps. Change it and you need to retune the learning rate (a linear scaling rule with warmup is the usual starting point).
- **Checkpoints and logs** are written by rank 0 only, after a barrier.

#### When the model does not fit: ZeRO and FSDP

Mixed-precision training with Adam keeps about **16 bytes per parameter**: 2 for the BF16/FP16 weights, 2 for their gradients, and 12 for the FP32 master weights and Adam's two moments. A 7-billion-parameter model needs 112 GB of model state before a single activation, on every GPU, under plain DDP. ZeRO removes the duplication in stages, for `N` GPUs and `Ψ` parameters:

| stage | sharded | bytes per GPU |
|---|---|---|
| 0 (DDP) | nothing | $16\Psi$ |
| 1 | optimizer state | $4\Psi + 12\Psi / N$ |
| 2 | + gradients | $2\Psi + 14\Psi / N$ |
| 3 (FSDP full shard) | + parameters | $16\Psi / N$ |

Stage 2 replaces the all-reduce with a reduce-scatter, so it costs no extra communication. Stage 3 must all-gather each layer's parameters before using them in the forward and again in the backward, about 1.5× the traffic of DDP. PyTorch's FSDP (`fully_shard`) implements stage 3, and stage 2 with resharding turned off.
