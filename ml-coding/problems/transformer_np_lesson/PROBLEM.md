# Lesson: a decoder block, shape by shape

The bugs that matter in a transformer do not crash. This program splits 3 tokens into 2 heads, twice. Tens are the token, units the head.

```python
import numpy as np

packed = np.array([[0, 1], [10, 11], [20, 21]])  # T = 3, H = 2, d = 1
wrong = packed.reshape(2, 3, 1)
right = packed.reshape(3, 2, 1).transpose(1, 0, 2)
print("wrong head 0:", wrong[0, :, 0], " right head 0:", right[0, :, 0])

def rope(x, m, base=10000.0):
    a = m * base ** (-np.arange(0, len(x), 2) / len(x))
    out = np.empty_like(x)
    out[0::2] = x[0::2] * np.cos(a) - x[1::2] * np.sin(a)
    out[1::2] = x[0::2] * np.sin(a) + x[1::2] * np.cos(a)
    return out

q, k = np.random.default_rng(0).normal(size=(2, 8))
same = [rope(q, m) @ rope(k, n) for m, n in ((5, 2), (105, 102))]
print("same distance, same score:", np.isclose(*same))

D, G, d, F = 4096, 8, 128, 14336   # width, key/value heads, head width, MLP width
print("millions per block:", (2 * D * D + 2 * D * G * d + 3 * D * F + 2 * D) / 1e6)
```

The program prints:

```text
wrong head 0: [ 0  1 10]  right head 0: [ 0 10 20]
same distance, same score: True
millions per block: 218.112
```

Both arrays have shape `H × T × d`. Only the values show that the first one mixed tokens and heads. Test with `T`, `H` and `d` all different, and with values you can recognize.

##### The block

```mermaid
flowchart TB
  x["x: T × D (residual stream)"] --> n1["RMSNorm"]
  n1 --> att["causal self-attention"]
  att --> a1(("add"))
  x --> a1
  a1 --> n2["RMSNorm"]
  n2 --> mlp["SwiGLU MLP: D → F → D"]
  mlp --> a2(("add"))
  a1 --> a2
  a2 --> out["T × D, to the next block"]
```

Each sublayer reads a normalized copy of the stream and adds its output back.

| Step | Operation | Shape |
|---|---|---|
| split heads | `Q.reshape(T, H, d).transpose(1, 0, 2)` | `H × T × d` |
| scores | `Q @ K.transpose(0, 2, 1) / sqrt(d)` | `H × T × T` |
| mask, softmax over the last axis | row = query, column = key | `H × T × T` |
| mix and merge | `(P @ V).transpose(1, 0, 2).reshape(T, H * d)` | `T × H·d` |
| output | `@ Wo` | `T × D` |

##### Grouped-query attention

Keys and values fill the cache, so models keep fewer of them: `G` key/value heads for `H` query heads. Query head `h` uses group `h // (H / G)`. `G = H` is standard attention and `G = 1` is multi-query attention. `Wk` and `Wv` shrink to `D × G·d`, and the cache shrinks with them.

##### Rotary positions

RoPE rotates each pair of coordinates of `q` and `k` by `position · base^(-2i/d)`. A dot product of two rotated vectors depends only on the difference of their angles, so a score depends on relative position. Values are not rotated.

Our code pairs coordinates `2i` and `2i + 1`. Hugging Face pairs `j` with `j + d/2`. Weights must be permuted when moving between the two.

##### RMSNorm and SwiGLU

$$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\operatorname{mean}(x^2) + \epsilon}} \odot g \qquad \operatorname{SwiGLU}(x) = \big(\operatorname{silu}(x W_\text{gate}) \odot x W_\text{up}\big) W_\text{down}$$

##### The loss is shifted

Logits at position `t` predict token `t + 1`: pair `logits[:, :-1]` with `tokens[:, 1:]`. Leave ignored targets out of both the sum and the count. Without the shift, the model learns to copy its input and the loss falls to 0.

##### Where to go next
- The [LLM gym](#/gym/llm/llm_blocks_lesson) has GPU versions of these pieces with benchmarks.
- The [inference engine track](#/gym/llm-fundamentals/inference_code_lesson) covers paged caches, prefix caching and continuous batching.
- *RoFormer* (Su et al.), *GQA* (Ainslie et al.), *GLU Variants Improve Transformer* (Shazeer).
