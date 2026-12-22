# Attention with a KV cache

**Level:** hard   **Teaches:** the KV cache, sequences of different lengths, merging partial softmax results

**Course:** read [Capstone projects: softmax, LayerNorm, FlashAttention](#/gym/cuda/projects_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

A chat model writes one token at a time. For each new token it compares one **query** with the keys of all earlier tokens, and mixes their values. The keys and values do not change, so they are kept in memory: the **KV cache**.

Compute this step for `B` conversations at once. Conversation `b` has one query, `q[b]`, and `length[b]` tokens in its cache. The cache has room for `L` tokens per conversation, and the slots after `length[b]` hold leftovers from earlier requests. Never use them.

Do `attention` first. There, many queries shared the same keys. Here every query has its own keys, so nothing can be shared, and the work of **one** query has to be split between threads.

## Example

```
B = 2, L = 3, d = 2                 "9, 9" and "7, 7" are leftovers

conversation 0:  q = [1, 0]   length = 2
    K = [1, 0]   V = [1, 2]       score 1 / sqrt(2) = 0.7071   weight 0.6698
        [0, 1]       [3, 4]       score 0                      weight 0.3302
        [9, 9]       [7, 7]       not used
    O[0] = 0.6698 * [1, 2] + 0.3302 * [3, 4] = [1.6605, 2.6605]

conversation 1:  q = [0, 2]   length = 1
    K = [1, 0]   V = [5, 6]       the only key, so its weight is 1
        [9, 9]       [7, 7]       not used
        [9, 9]       [7, 7]       not used
    O[1] = [5, 6]
```

## Arguments

| Name     | Type           | Shape       | Role   |
| -------- | -------------- | ----------- | ------ |
| `q`      | `const float*` | `B × d`     | input  |
| `K`      | `const float*` | `B × L × d` | input  |
| `V`      | `const float*` | `B × L × d` | input  |
| `length` | `const int*`   | `B`         | input  |
| `O`      | `float*`       | `B × d`     | output |
| `B`      | `int`          |             | size   |
| `L`      | `int`          |             | size   |
| `d`      | `int`          |             | size   |

Key `j` of conversation `b` starts at `K[(b * L + j) * d]`, and the same for `V`. `length[b]` is between 1 and `L`, and `d` is at most 128.

## Formula

For each conversation `b`, over `j` from 0 to `length[b] - 1`:

```
s[j] = (sum over c of q[b, c] * K[b, j, c]) / sqrt(d)
p    = softmax(s)
O[b] = sum over j of p[j] * V[b, j]
```

## How to think about it

One warp per query, as in the simple version of `attention`, is correct. But there are only 256 queries in the benchmark, so 256 warps would have to do all the work, and most of the GPU would have nothing to do.

So split the keys of one conversation between several warps. Each warp runs the one-pass softmax on its share and ends with three things: its largest score `m`, its sum of weights `l`, and its weighted sum `acc`.

The new part is to **merge** them. Each warp's `l` and `acc` were computed relative to its own `m`. Bring all of them to the largest maximum, then add:

```
m = max(m_a, m_b)
l = l_a * exp(m_a - m)  +  l_b * exp(m_b - m)
acc   the same way
```

A warp may get no key at all, when a conversation is shorter than the number of warps. Its `m` is still `-INFINITY`, and `exp(-INFINITY)` is 0, so it adds nothing.

Each key and value is read once and used for one multiply-add. That makes this kernel limited by memory, unlike `attention`.

## In an interview

This is the kernel behind the speed of a chatbot's answer. Interviewers ask what limits it, and then what you would change in the cache.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why is prefill limited by arithmetic and decoding by memory?
- The lengths differ a lot between conversations. What does that do to your kernel, and how would you fix it?
- How large is the KV cache of a model with 32 layers, 32 heads of size 128 and 8K tokens, in FP16? Name two ways to make it smaller.
