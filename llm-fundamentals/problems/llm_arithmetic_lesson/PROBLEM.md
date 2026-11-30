# Lesson: counting parameters, FLOPs, bytes and seconds

A staff-level LLM interview, and most real planning meetings, run on five estimates done in your head: how big is the
model, how much compute does training take, how long on our cluster, how much memory per GPU, and how fast will it
serve. All five follow from a few formulas and a handful of hardware numbers.

##### Hardware numbers to remember

| GPU | dense BF16 | HBM | bandwidth |
|---|---|---|---|
| A100 80 GB | 312 TFLOP/s | 80 GB | 2.0 TB/s |
| H100 SXM | 989 TFLOP/s | 80 GB | 3.35 TB/s |
| H200 | 989 TFLOP/s | 141 GB | 4.8 TB/s |
| B200 | about 2,250 TFLOP/s | 180 GB | 8 TB/s |

(FP8 doubles the FLOP/s on Hopper and Blackwell. Marketing sheets often quote sparse numbers, another factor of two:
use dense.)

##### Parameters from a config

Per decoder block, without biases, with width `D`, `H` query heads of width `d = D/H`, `G` key/value heads and MLP
width `F`:

- attention: `D·D` (queries) + `2·D·G·d` (keys, values) + `D·D` (output);
- MLP: `3·D·F` for SwiGLU, `2·D·F` for a GELU MLP;
- two norm vectors, `2·D`.

The model adds the embedding `V·D`, the unembedding `V·D` (unless tied), and a final norm. For a dense model the rule
of thumb is about `12·L·D²` parameters in the blocks (attention `4D²` plus a GELU MLP of width `4D`, `8D²`).

##### Training compute: 6ND

A forward pass costs about `2N` FLOPs per token (one multiply and one add per weight), and the backward pass about
twice that, so training costs

$$C \approx 6\,N\,D_{\text{tokens}}$$

plus attention's `O(T²)` term, which is small below a context of a few thousand tokens for large models. Chinchilla's
compute-optimal recipe is about 20 tokens per parameter; modern models train far past it (Llama 3 8B saw 15T tokens,
almost 2,000 per parameter) because inference cost depends on `N` and not on how long you trained.

##### From FLOPs to days: MFU

**Model FLOPs utilization** is the useful training FLOP/s divided by the hardware's peak:
$\text{MFU} = 6 N \cdot \text{tokens per second} / \text{peak}$. Well-tuned large runs reach 35 to 55%. Then

$$\text{time} = \frac{6 N D_{\text{tokens}}}{n_{\text{GPU}} \cdot \text{peak} \cdot \text{MFU}}$$

##### Memory for training

Mixed-precision training with Adam keeps, per parameter: BF16 weights (2 bytes), BF16 gradients (2), an FP32 master
copy (4) and Adam's two FP32 moments (8). That is **16 bytes per parameter** before activations, so a 7B model needs
112 GB of state: it does not fit on one 80 GB GPU without sharding (the next track). Activations grow with batch size
times sequence length times `D` times the number of layers, and are cut by **activation checkpointing** (recompute
the forward pass of each block during the backward pass, for about a third more compute).

##### Inference: prefill and decode

Generation has two phases with opposite bottlenecks:

```mermaid
flowchart LR
  P["prefill: all prompt tokens in one pass; many FLOPs per byte of weights: compute-bound"] --> D["decode: one token per sequence per pass; every weight read for a few FLOPs: memory-bound"]
```

In a decode step with batch `B`, the GPU reads all the weights (`N · bytes_per_param`) plus each sequence's KV cache,
and does `2·N·B` FLOPs. With BF16 weights the arithmetic intensity is about `B` FLOPs per byte. The H100's ridge point
is `989 / 3.35 ≈ 295` FLOPs per byte, so decode stays memory-bound until the batch reaches a few hundred sequences.
At batch 1, the token rate is simply bandwidth divided by model bytes: a 70B BF16 model (140 GB) on one H100 could do at
most `3.35 TB/s / 140 GB ≈ 24` tokens per second. This is the most important number in serving: it is why
quantization (fewer bytes), batching (more tokens per byte read) and speculative decoding (more tokens per pass) exist.

##### Where to go next
- *Scaling Laws for Neural Language Models* (Kaplan et al.), *Training Compute-Optimal Large Language Models*
  (Hoffmann et al.), *PaLM* (Chowdhery et al.) for the MFU definition.
- The CUDA course's roofline lesson, and the transformer track of the ML coding gym for the parameter count in code.
