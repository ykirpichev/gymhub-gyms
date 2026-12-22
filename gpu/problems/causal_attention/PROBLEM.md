# Causal flash attention

**Level:** hard   **Teaches:** FlashAttention with a causal mask, skipping work, one block per (head, query tile)

**Course:** read [Capstone projects: softmax, LayerNorm, FlashAttention](#/gym/cuda/projects_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Compute the attention of a language model that reads from left to right: every token may look at itself and at earlier tokens, never at later ones. There are `H` heads, and each is a separate problem of the same shape.

This is what a model like GPT or Llama runs in every layer during training, and when it reads a prompt. It is `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)` on float32.

Do `attention` first. Two things are new: the heads, and the rule about later tokens. That rule hides half of the scores, so a good kernel does half of the work.

## Example

```
H = 1, L = 2, d = 2
Q = [[1, 0],     K = [[1, 0],     V = [[1, 2],
     [0, 2]]          [0, 1]]          [3, 4]]

who may look at whom:     key 0   key 1
               token 0     yes     no
               token 1     yes     yes

token 0 sees only itself:
    O[0] = V[0] = [1, 2]
token 1 sees both:
    scores [0, 1.4142], weights [0.1956, 0.8044]
    O[1] = 0.1956 * [1, 2] + 0.8044 * [3, 4] = [2.6089, 3.6089]
```

## Arguments

| Name | Type           | Shape       | Role   |
| ---- | -------------- | ----------- | ------ |
| `Q`  | `const float*` | `H × L × d` | input  |
| `K`  | `const float*` | `H × L × d` | input  |
| `V`  | `const float*` | `H × L × d` | input  |
| `O`  | `float*`       | `H × L × d` | output |
| `H`  | `int`          |             | size   |
| `L`  | `int`          |             | size   |
| `d`  | `int`          |             | size   |

Row `i` of head `h` starts at `Q[(h * L + i) * d]`, and the same for `K`, `V` and `O`. `d` is at most 128.

## Formula

For each head separately:

```
S[i, j] = (sum over k of Q[i, k] * K[j, k]) / sqrt(d)      for j <= i
S[i, j] = -infinity                                         for j > i
P[i, :] = softmax(S[i, :])
O[i, k] = sum over j of P[i, j] * V[j, k]
```

Row 0 attends only to itself, so `O[0] = V[0]`.

## How to think about it

Start from your `attention` kernel. Each block owns one head and one tile of `BLOCK_N` query rows, and walks over the keys in tiles of `BLOCK_M`, keeping a running max, a running sum and an output accumulator per query row.

The mask changes two things. Inside a tile that straddles the diagonal, scores with `j > i` must become `-inf` before the softmax update. And every key tile that lies entirely after the query tile contributes nothing, so do not load it at all: the loop over key tiles for query tile `q` can stop at the diagonal. That halves the work, and the benchmark counts only the unmasked half, so a kernel that computes everything and masks it scores half the TFLOP/s.

<figure class="diagram"><svg viewBox="0 0 680 240" width="680" role="img" aria-label="Flash attention: one query block streams over key blocks with an online softmax">
<text x="210.0" y="16" class="d-text" text-anchor="middle">Kᵀ blocks (keys and values)</text>
<text x="106" y="134.0" class="d-text" text-anchor="end">Q blocks</text>
<rect x="120" y="22" width="30" height="14" rx="0" class="d-b"/>
<rect x="150" y="22" width="30" height="14" rx="0" class="d-b"/>
<rect x="180" y="22" width="30" height="14" rx="0" class="d-b"/>
<rect x="210" y="22" width="30" height="14" rx="0" class="d-fill"/>
<rect x="240" y="22" width="30" height="14" rx="0" class="d-fill"/>
<rect x="270" y="22" width="30" height="14" rx="0" class="d-fill"/>
<rect x="110" y="44" width="6" height="30" rx="0" class="d-fill"/>
<rect x="110" y="74" width="6" height="30" rx="0" class="d-fill"/>
<rect x="110" y="104" width="6" height="30" rx="0" class="d-a"/>
<rect x="110" y="134" width="6" height="30" rx="0" class="d-fill"/>
<rect x="110" y="164" width="6" height="30" rx="0" class="d-fill"/>
<rect x="110" y="194" width="6" height="30" rx="0" class="d-fill"/>
<rect x="120" y="44" width="30" height="30" rx="0" class="d-box"/>
<path d="M120,44 L150,74" class="d-line"/>
<rect x="150" y="44" width="30" height="30" rx="0" class="d-fill"/>
<rect x="180" y="44" width="30" height="30" rx="0" class="d-fill"/>
<rect x="210" y="44" width="30" height="30" rx="0" class="d-fill"/>
<rect x="240" y="44" width="30" height="30" rx="0" class="d-fill"/>
<rect x="270" y="44" width="30" height="30" rx="0" class="d-fill"/>
<rect x="120" y="74" width="30" height="30" rx="0" class="d-box"/>
<rect x="150" y="74" width="30" height="30" rx="0" class="d-box"/>
<path d="M150,74 L180,104" class="d-line"/>
<rect x="180" y="74" width="30" height="30" rx="0" class="d-fill"/>
<rect x="210" y="74" width="30" height="30" rx="0" class="d-fill"/>
<rect x="240" y="74" width="30" height="30" rx="0" class="d-fill"/>
<rect x="270" y="74" width="30" height="30" rx="0" class="d-fill"/>
<rect x="120" y="104" width="30" height="30" rx="0" class="d-a"/>
<text x="135.0" y="123" class="d-text" text-anchor="middle">1</text>
<rect x="150" y="104" width="30" height="30" rx="0" class="d-a"/>
<text x="165.0" y="123" class="d-text" text-anchor="middle">2</text>
<rect x="180" y="104" width="30" height="30" rx="0" class="d-a"/>
<path d="M180,104 L210,134" class="d-line"/>
<text x="195.0" y="123" class="d-text" text-anchor="middle">3</text>
<rect x="210" y="104" width="30" height="30" rx="0" class="d-fill"/>
<text x="225.0" y="123" class="d-muted" text-anchor="middle">skip</text>
<rect x="240" y="104" width="30" height="30" rx="0" class="d-fill"/>
<text x="255.0" y="123" class="d-muted" text-anchor="middle">skip</text>
<rect x="270" y="104" width="30" height="30" rx="0" class="d-fill"/>
<text x="285.0" y="123" class="d-muted" text-anchor="middle">skip</text>
<rect x="120" y="134" width="30" height="30" rx="0" class="d-box"/>
<rect x="150" y="134" width="30" height="30" rx="0" class="d-box"/>
<rect x="180" y="134" width="30" height="30" rx="0" class="d-box"/>
<rect x="210" y="134" width="30" height="30" rx="0" class="d-box"/>
<path d="M210,134 L240,164" class="d-line"/>
<rect x="240" y="134" width="30" height="30" rx="0" class="d-fill"/>
<rect x="270" y="134" width="30" height="30" rx="0" class="d-fill"/>
<rect x="120" y="164" width="30" height="30" rx="0" class="d-box"/>
<rect x="150" y="164" width="30" height="30" rx="0" class="d-box"/>
<rect x="180" y="164" width="30" height="30" rx="0" class="d-box"/>
<rect x="210" y="164" width="30" height="30" rx="0" class="d-box"/>
<rect x="240" y="164" width="30" height="30" rx="0" class="d-box"/>
<path d="M240,164 L270,194" class="d-line"/>
<rect x="270" y="164" width="30" height="30" rx="0" class="d-fill"/>
<rect x="120" y="194" width="30" height="30" rx="0" class="d-box"/>
<rect x="150" y="194" width="30" height="30" rx="0" class="d-box"/>
<rect x="180" y="194" width="30" height="30" rx="0" class="d-box"/>
<rect x="210" y="194" width="30" height="30" rx="0" class="d-box"/>
<rect x="240" y="194" width="30" height="30" rx="0" class="d-box"/>
<rect x="270" y="194" width="30" height="30" rx="0" class="d-box"/>
<path d="M270,194 L300,224" class="d-line"/>
<path d="M128,146 L202,146" class="d-line" marker-end="url(#d-arrow)"/>
<text x="330" y="30" class="d-text" text-anchor="start">For query block i (here i = 2):</text>
<text x="330" y="49" class="d-muted" text-anchor="start">  m, l, acc ← −∞, 0, 0 in registers / SRAM</text>
<text x="330" y="68" class="d-muted" text-anchor="start">  for key block j = 0 … i (in order 1, 2, 3):</text>
<text x="330" y="87" class="d-muted" text-anchor="start">    s = q kᵀ / √d          (on chip only)</text>
<text x="330" y="106" class="d-muted" text-anchor="start">    m′ = max(m, rowmax(s)); α = exp(m − m′)</text>
<text x="330" y="125" class="d-muted" text-anchor="start">    l = α·l + Σ exp(s − m′)</text>
<text x="330" y="144" class="d-muted" text-anchor="start">    acc = α·acc + exp(s − m′) · v</text>
<text x="330" y="163" class="d-muted" text-anchor="start">  out = acc / l</text>
<text x="330" y="182" class="d-muted" text-anchor="start"></text>
<text x="330" y="201" class="d-text" text-anchor="start">Blocks above the diagonal are skipped (causal);</text>
<text x="330" y="220" class="d-text" text-anchor="start">the diagonal block is masked inside.</text>
<text x="330" y="239" class="d-text" text-anchor="start">The n × m score matrix never reaches HBM.</text>
</svg>
<figcaption>Causal flash attention over a 6 × 6 grid of score tiles. One query block (highlighted) visits key blocks left to right, keeping only a running max, a running sum and an output accumulator per row.</figcaption></figure>

Query tiles near the end of the sequence do more work than tiles near the start. With many heads there are enough blocks to keep the GPU busy anyway, but think about which order they are launched in.

## In an interview

Flash attention with a causal mask: block skipping and the diagonal tiles are the details interviewers probe.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Which key blocks can a query block skip, and how much work does that save?
- How do you mask inside the diagonal tile, and what must a fully masked row produce?
- How does decoding with a KV cache change the shape of this problem?

## This version and the other one

This is the kernel version: you write the tiled loop yourself in CUDA and are benchmarked in TFLOP/s. The LLM gym's `causal_attention` is the PyTorch version over batched tensors with padding, where the point is to get the mask right and to avoid materializing more than you need.
