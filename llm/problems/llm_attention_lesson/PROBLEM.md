# Lesson: attention and the decode step on a GPU

Attention is where a language model's memory goes: the score matrix during prefill, and the KV cache during decode.
This track writes both. The ideas (why we cache keys and values, grouped-query attention, rotary positions) are taught
in [positions, attention variants and the KV cache](#/gym/llm-fundamentals/positions_kv_lesson); how a server lays
out the cache in blocks is in [an inference engine in code](#/gym/llm-fundamentals/inference_code_lesson). Here you
make them run on batched CUDA tensors.

##### Prefill: the score matrix

Full causal attention over `T` tokens builds a `T × T` score matrix per head. At `T = 4096` with 32 heads in float32
that is 2 GiB per sequence, written once and read back for the softmax and again for the product with `V`. That is
why the exercises benchmark the memory you touch, and why FlashAttention (which never stores the matrix) exists. In
PyTorch, build the mask once with `torch.ones(T, T).triu(1)`-style comparisons on `arange`, apply it with
`masked_fill(-inf)`, and keep the softmax stable.

##### Grouped-query attention without copies

With GQA, `H` query heads share `H_kv` key/value heads. The tempting answer is `k.repeat_interleave(H // H_kv)`, which
writes a full copy of the keys and values. Reshape the queries to `[B, H_kv, G, T, Dh]` instead and let the matmul
broadcast over the group dimension: the same answer, with no copy. This is also why GQA shrinks the KV cache by
`H / H_kv`.

##### Decode: one token against the cache

During decode each sequence adds one token, and its query reads every cached key and value. The work is tiny; the
bytes are not. A decode step is **memory-bound**: its time is the size of the cache it reads divided by bandwidth.
So the rules are: read the cache once, never copy it, and handle a batch of different lengths with a mask built from
`torch.arange(L) < lengths[:, None]`, not a loop.

- A **padded** cache (`kv_cache_decode`) preallocates `L` slots per sequence. Simple and fast to index, but it
  reserves memory for the maximum length.
- A **paged** cache (`paged_attention_decode`) stores blocks in a shared pool and gives each sequence a block table,
  as vLLM does. Your kernel gathers each sequence's blocks through its table, then masks by length. The allocator that
  hands out those blocks is the CPU exercise [a paged KV-cache allocator](#/gym/llm-fundamentals/paged_kv_allocator).

##### This track

- **`rope`**: rotate channel pairs by position-dependent angles, in the `rotate_half` layout Llama uses. Build the
  angle table once and broadcast it over batch and heads.
- **`causal_attention`**: masked, stable, batched; the CPU version is ML coding's
  [`scaled_dot_product_attention`](#/gym/ml-coding/scaled_dot_product_attention).
- **`gqa_attention`**: grouped heads by broadcasting, not copying.
- **`kv_cache_decode`**: one decode step against a padded cache with a different length per sequence. The CPU
  version is ML coding's [`kv_cache`](#/gym/ml-coding/kv_cache).
- **`paged_attention_decode`**: the same step through block tables.

For the serving system around these kernels (how many sequences fit, what a step costs, batching), see
[the serving deep dive](#/gym/llm-fundamentals/serving_lesson).
