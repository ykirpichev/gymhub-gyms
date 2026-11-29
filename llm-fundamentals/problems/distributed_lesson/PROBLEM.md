# Lesson: splitting a training run across GPUs

The previous track ended with a problem: a 7B model needs 112 GB of training state, and a 70B model needs over a
terabyte. Distributed training answers two questions at once: how to fit the model, and how to keep thousands of GPUs
busy. Each form of parallelism splits a different dimension.

| parallelism | splits | communicates | where it lives |
|---|---|---|---|
| data (DP) | the batch | gradients (all-reduce) | across nodes |
| ZeRO / FSDP | optimizer state, gradients, weights | reduce-scatter and all-gather | across nodes |
| tensor (TP) | each weight matrix | activations, twice per layer | inside a node (NVLink) |
| pipeline (PP) | the layers | activations between stages | across nodes |
| sequence / context (SP, CP) | the sequence | activations, keys and values | for long contexts |
| expert (EP) | the experts of an MoE layer | tokens (all-to-all) | MoE models |

##### Data parallelism and the all-reduce

Every GPU holds the whole model, processes a different slice of the batch, and the gradients are averaged with an
**all-reduce** before the step. The ring algorithm does it in two phases (reduce-scatter, then all-gather), and each GPU
sends and receives

$$2\,\frac{g - 1}{g}\,S$$

bytes for a buffer of `S` bytes over `g` GPUs: almost `2S`, independent of `g`. That is why data parallelism scales:
the traffic per GPU does not grow with the cluster. Gradients are reduced bucket by bucket while the backward pass is
still running, so communication overlaps computation.

##### ZeRO and FSDP: stop replicating state

Plain DP stores all 16 bytes per parameter on every GPU. **ZeRO** shards them:

| stage | sharded across the `g` GPUs | bytes per parameter per GPU |
|---|---|---|
| 0 (plain DP) | nothing | 16 |
| 1 | optimizer state (12 bytes) | 2 + 2 + 12/g |
| 2 | + gradients | 2 + 14/g |
| 3 (= FSDP) | + weights | 16/g |

Stage 3 gathers each layer's weights just before it runs (all-gather) and frees them after, and reduce-scatters the
gradients: 1.5 times the traffic of plain DP, in exchange for state that shrinks linearly with the number of GPUs.
PyTorch FSDP and DeepSpeed ZeRO-3 are the two common implementations.

##### Tensor parallelism

Megatron-style TP splits each matrix of a block across GPUs: the first MLP matrix by columns, the second by rows, so
each GPU computes a slice of the hidden layer with no communication in between, and one **all-reduce** at the end of
the MLP combines the partial outputs. Attention is split by heads the same way. That is two all-reduces of the
activations per layer in the forward pass (and two in the backward), on the critical path: TP needs NVLink bandwidth
and stays inside a node (degree 8 or less).

##### Pipeline parallelism and the bubble

PP gives each of `p` stages a contiguous group of layers. A batch is cut into `m` **micro-batches** that flow through
the stages; at the start and end of each step some stages wait. With the GPipe or 1F1B schedule, the idle fraction is

$$\text{bubble} = \frac{p - 1}{m + p - 1}$$

so you need many micro-batches per stage (`m ≥ 4p` is a common rule). Interleaved schedules (several smaller stages
per GPU) and zero-bubble schedules shrink it further. PP sends only activations at stage boundaries, so it tolerates
slower links between nodes.

##### Long sequences and experts

**Sequence parallelism** shards the activations of norms and dropout along the sequence inside a TP group; **context
parallelism** (ring attention) splits a very long sequence across GPUs and passes key/value blocks around a ring.
**Expert parallelism** places the experts of an MoE layer on different GPUs and routes tokens to them with two
**all-to-all** exchanges per MoE layer; its cost depends on load balance.

##### Putting it together

A common recipe for a dense model: TP inside the node (up to 8), PP across nodes only if the model does not fit with
TP and FSDP alone, and data parallelism (with ZeRO-1 or FSDP) across everything else. The product of the degrees is
the number of GPUs: 3D parallelism. Choose the smallest TP and PP that fit, because they cost the most efficiency.

```mermaid
flowchart TB
  C["1,024 GPUs = 128 nodes x 8"] --> TP["TP = 8 inside each node (NVLink)"]
  C --> PP["PP = 4 across nodes (layers split in 4 stages)"]
  C --> DP["DP = 32 replicas of the TP x PP grid, with ZeRO-1"]
```

##### Where to go next
- *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (Rajbhandari et al.); *Megatron-LM*
  (Shoeybi et al.) and *Efficient Large-Scale Language Model Training on GPU Clusters* (Narayanan et al.); the
  PyTorch FSDP paper (Zhao et al.).
- The CUDA course's multi-GPU track for NCCL and the ring all-reduce in code.
