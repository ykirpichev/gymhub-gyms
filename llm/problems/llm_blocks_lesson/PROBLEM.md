# Lesson: writing model layers for a GPU

Every exercise in this gym is a piece of a language model, written in PyTorch on batched CUDA tensors and graded
twice: once for correctness against a reference, and once with a benchmark on your GPU. The concepts are taught
elsewhere on GymHub; this gym is where you make them fast. If a formula below is new, read the concept first:
[the transformer block](#/gym/llm-fundamentals/transformer_block_lesson) in LLM and GenAI fundamentals, or
[a transformer from scratch in NumPy](#/gym/ml-coding/transformer_np_lesson) in ML coding.

##### How a GPU sees your PyTorch

Each PyTorch call on a CUDA tensor launches one or more **kernels**. A kernel launch costs a few microseconds, and
each kernel reads its inputs from and writes its outputs to GPU memory (HBM). So the two things that decide your
benchmark are:

- **How many kernels you launch.** A Python loop over the batch, the heads or the experts launches one small kernel
  per iteration and leaves most of the GPU idle. Write the whole batch as one tensor expression instead.
- **How many bytes go through memory.** Most layers in this gym do only a few FLOPs per byte, so they are
  **memory-bound**: the time is bytes moved divided by bandwidth. Every intermediate tensor you materialise, and every
  `.contiguous()`, `.repeat()` or `torch.cat` that copies, is paid for in bytes.

The exceptions are the matmuls (`@`, `torch.matmul`, `F.linear`): those are **compute-bound** at real sizes, so the
win there is doing fewer FLOPs, not fewer bytes.

##### Patterns that recur

| pattern | instead of | why |
|---|---|---|
| reduce over the last dimension with `keepdim=True`, then broadcast | a loop over rows | one kernel per step, no shape juggling |
| one matmul against concatenated weights | two matmuls on the same input | reads the input once, fills the GPU better |
| `expand` or `view` to broadcast | `repeat` or `repeat_interleave` | a view costs no memory; a copy costs a full write |
| subtract the row max before `exp`, or `torch.logsumexp` | a plain softmax | stays finite for large logits |
| `gather`, `index_select`, `scatter_add_` | Python indexing in a loop | data-dependent work stays on the GPU |

##### This track

- **`rms_norm`**: a reduction over the last dimension and a broadcasted scale. Compute in float32 and keep the
  epsilon inside the square root.
- **`swiglu_mlp`**: `down(silu(x W_gate) * (x W_up))`. Two matmuls and an elementwise gate; almost all the time is
  in the matmuls, so the fusion that pays is one matmul against `[W_gate; W_up]`.
- **`moe_layer`**: route each token to its top-k experts, run each expert only on its tokens, and combine with the
  router weights. The trap is a loop over tokens; a loop over *experts* with gathered token groups and a
  `scatter_add_` back is the standard answer. Concept: [experts, tokens and scaling](#/gym/llm-fundamentals/moe_tokens_scaling_lesson).
- **`cross_entropy`**: log-softmax over a large vocabulary with `logsumexp`, ignored targets masked out of the mean,
  and label smoothing. The CPU version is ML coding's [`softmax_cross_entropy`](#/gym/ml-coding/softmax_cross_entropy).
- **`lora_linear`**: `x W^T + scale · (x A^T) B^T`. Associativity is the whole exercise: `(x A^T) B^T` costs `r`
  times fewer FLOPs than forming `B A` first. Concept: [parameter-efficient fine-tuning](#/gym/llm-fundamentals/peft_lesson);
  CPU version: ML coding's [`lora_linear`](#/gym/ml-coding/lora_linear).

> [!TIP]
> Get it right first, then read the benchmark. The editorial of each exercise shows the vectorised answer and what
> the profile looks like; for the profiler itself, see the CUDA course's profiling track.
