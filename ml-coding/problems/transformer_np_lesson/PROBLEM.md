# Lesson: a decoder block, shape by shape

**Interview warm-up**

A tensor stores two attention heads at each of three time steps. The tens digit marks the time step and the units digit marks the head. What is the order of the six values in memory?

The language-model track had you write attention on its own. Interviews at labs and on applied-ML teams increasingly
ask for the whole block ("implement a GPT forward pass"), and the bugs that matter are shape bugs that do not crash.
This track builds the block a Llama- or Qwen-style model uses, one piece per exercise, then puts it together.

##### The block

```mermaid
flowchart TB
  x["x: T × D (residual stream)"] --> n1["RMSNorm"]
  n1 --> att["causal self-attention (H query heads, G key/value heads)"]
  att --> a1(("add"))
  x --> a1
  a1 --> n2["RMSNorm"]
  n2 --> mlp["SwiGLU MLP: D → F → D"]
  mlp --> a2(("add"))
  a1 --> a2
  a2 --> out["T × D, to the next block"]
```

Everything reads from the residual stream and **adds** back to it. The norms sit *before* each sublayer (pre-norm),
so the stream itself is never normalized until the very end, which is what lets deep stacks train without warmup
tricks.

##### Heads: split, attend, merge

With model width `D`, `H` heads and head width `d = D / H`:

| step | operation | shape |
|---|---|---|
| project | `Q = x @ Wq` | `T × D` |
| split heads | `Q.reshape(T, H, d)` | `T × H × d` |
| heads first | `.transpose(1, 0, 2)` | `H × T × d` |
| scores | `Q @ K.transpose(0, 2, 1) / sqrt(d)` | `H × T × T` |
| mask + softmax | over the last axis | `H × T × T` |
| mix values | `P @ V` | `H × T × d` |
| merge | `.transpose(1, 0, 2).reshape(T, D)` | `T × D` |
| output | `@ Wo` | `T × D` |

The classic silent bug is `Q.reshape(H, T, d)` instead of reshape-then-transpose: the shapes are right, and the heads
are made of the wrong numbers.

##### Grouped-query attention

Keys and values dominate inference memory (the KV cache), so modern models keep fewer of them: `G` key/value heads
shared by `H` query heads, `H / G` query heads per group. Query head `h` uses key/value head `h // (H / G)`.
`G = H` is ordinary multi-head attention, `G = 1` is multi-query attention. `Wk` and `Wv` shrink to `D × G·d`, and so
does the cache.

##### Rotary position embeddings

RoPE encodes position by **rotating** each pair of coordinates of `q` and `k` by an angle proportional to the position.
For pair `i` (coordinates `2i` and `2i + 1`) of a head of width `d`, the frequency is
$\theta_i = \text{base}^{-2i/d}$ with base 10000, and at position `m`:

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

Rotations preserve dot products up to the difference of their angles, so $q_m \cdot k_n$ depends only on $m - n$: the
attention score sees **relative** position, without any learned position table. RoPE is applied to `q` and `k` after
the head split and never to `v`. (Hugging Face's Llama code pairs coordinate `j` with `j + d/2` instead of `2i` with
`2i + 1`; it is the same rotation on a permuted layout, and loading weights with the wrong convention is a classic
porting bug.)

##### RMSNorm and SwiGLU

$$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\operatorname{mean}(x^2) + \epsilon}} \odot g \qquad \operatorname{SwiGLU}(x) = \big(\operatorname{silu}(x W_{\text{gate}}) \odot x W_{\text{up}}\big) W_{\text{down}}$$

RMSNorm drops LayerNorm's mean and bias: cheaper, and as good in practice. SwiGLU has three matrices instead of two,
so `F` is usually about `8D/3` (rounded to a multiple of 256) to keep the parameter count of a `4D` GELU MLP.
`silu(z) = z · sigmoid(z)`.

##### Parameters, per block

With no biases: attention `D·D` for `Wq` and `Wo`, `D·G·d` for `Wk` and `Wv`; MLP `3·D·F`; two norm vectors of `D`.
A model adds the embedding (`V·D`), a final norm, and the unembedding (another `V·D`, unless it is **tied** to the
embedding).

##### The loss and its shift

The logits at position `t` predict token `t + 1`. So the loss pairs `logits[:, :-1]` with `tokens[:, 1:]`, and padding
or prompt tokens that should not be learned are marked in the targets with an ignore value (PyTorch: `-100`) and left
out of the **mean**. Forgetting the shift trains the model to copy its input, and the loss falls beautifully to zero.

##### Where to go next
- The [LLM gym](#/gym/llm/llm_blocks_lesson) has GPU versions of RMSNorm, SwiGLU, RoPE and causal attention with benchmarks.
- What a server does with this block between two tokens (paged KV cache, prefix caching, continuous batching, speculative decoding) is the [inference engine track](#/gym/llm-fundamentals/inference_code_lesson) in the LLM and GenAI fundamentals course.
- *RoFormer* (Su et al.) for RoPE, *GQA* (Ainslie et al.) for grouped queries, *GLU Variants Improve Transformer*
  (Shazeer) for SwiGLU.
