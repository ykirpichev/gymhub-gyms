# 1D convolution

**Level:** easy   **Teaches:** sliding windows, data reuse, shared and constant memory

**Course:** read [The memory hierarchy](#/gym/cuda/memory_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Slide a short list of weights `W` along a long signal `A`. At every position, multiply the values that lie on top of each other and add up the products. This is how a filter smooths a signal, or finds a pattern in it.

`W` must fit completely inside `A`, so there is no padding, and `C` is shorter than `A` by `K - 1`.

## Example

```
A = [1, 2, 3, 4]        N = 4
W = [1, 0, -1]          K = 3, so C has 4 - 3 + 1 = 2 values

position 0:   1  2  3  4
              1  0 -1            1*1 + 2*0 + 3*(-1) = -2
position 1:   1  2  3  4
                 1  0 -1         2*1 + 3*0 + 4*(-1) = -2

C = [-2, -2]
```

Look at the inputs: 2 and 3 were used at both positions. With a longer `W`, almost every input is used `K` times.

<figure class="diagram"><svg viewBox="0 0 680 222" width="680" role="img" aria-label="1D convolution: neighbouring outputs share inputs">
<text x="20" y="18" class="d-text" text-anchor="start">K = 3. Which inputs does each output need?</text>
<text x="108" y="49" class="d-text" text-anchor="end">A</text>
<rect x="120" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="146.0" y="49.0" class="d-text" text-anchor="middle">0</text>
<rect x="172" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="198.0" y="49.0" class="d-text" text-anchor="middle">1</text>
<rect x="224" y="32" width="52" height="26" rx="0" class="d-a"/>
<text x="250.0" y="49.0" class="d-text" text-anchor="middle">2</text>
<rect x="276" y="32" width="52" height="26" rx="0" class="d-a"/>
<text x="302.0" y="49.0" class="d-text" text-anchor="middle">3</text>
<rect x="328" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="354.0" y="49.0" class="d-text" text-anchor="middle">4</text>
<rect x="380" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="406.0" y="49.0" class="d-text" text-anchor="middle">5</text>
<rect x="432" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="458.0" y="49.0" class="d-text" text-anchor="middle">6</text>
<rect x="484" y="32" width="52" height="26" rx="0" class="d-box"/>
<text x="510.0" y="49.0" class="d-text" text-anchor="middle">7</text>
<text x="108" y="91" class="d-text" text-anchor="end">C[0]</text>
<rect x="120" y="74" width="52" height="24" rx="0" class="d-b"/>
<text x="146.0" y="90.0" class="d-text" text-anchor="middle">W[0]</text>
<rect x="172" y="74" width="52" height="24" rx="0" class="d-b"/>
<text x="198.0" y="90.0" class="d-text" text-anchor="middle">W[1]</text>
<rect x="224" y="74" width="52" height="24" rx="0" class="d-b"/>
<text x="250.0" y="90.0" class="d-text" text-anchor="middle">W[2]</text>
<text x="108" y="121" class="d-text" text-anchor="end">C[1]</text>
<rect x="172" y="104" width="52" height="24" rx="0" class="d-b"/>
<text x="198.0" y="120.0" class="d-text" text-anchor="middle">W[0]</text>
<rect x="224" y="104" width="52" height="24" rx="0" class="d-b"/>
<text x="250.0" y="120.0" class="d-text" text-anchor="middle">W[1]</text>
<rect x="276" y="104" width="52" height="24" rx="0" class="d-b"/>
<text x="302.0" y="120.0" class="d-text" text-anchor="middle">W[2]</text>
<text x="108" y="151" class="d-text" text-anchor="end">C[2]</text>
<rect x="224" y="134" width="52" height="24" rx="0" class="d-b"/>
<text x="250.0" y="150.0" class="d-text" text-anchor="middle">W[0]</text>
<rect x="276" y="134" width="52" height="24" rx="0" class="d-b"/>
<text x="302.0" y="150.0" class="d-text" text-anchor="middle">W[1]</text>
<rect x="328" y="134" width="52" height="24" rx="0" class="d-b"/>
<text x="354.0" y="150.0" class="d-text" text-anchor="middle">W[2]</text>
<text x="108" y="181" class="d-text" text-anchor="end">C[3]</text>
<rect x="276" y="164" width="52" height="24" rx="0" class="d-b"/>
<text x="302.0" y="180.0" class="d-text" text-anchor="middle">W[0]</text>
<rect x="328" y="164" width="52" height="24" rx="0" class="d-b"/>
<text x="354.0" y="180.0" class="d-text" text-anchor="middle">W[1]</text>
<rect x="380" y="164" width="52" height="24" rx="0" class="d-b"/>
<text x="406.0" y="180.0" class="d-text" text-anchor="middle">W[2]</text>
<text x="550" y="49" class="d-muted" text-anchor="start">A[2] and A[3] are</text>
<text x="550" y="67" class="d-muted" text-anchor="start">needed three times</text>
<text x="120" y="214" class="d-muted" text-anchor="start">C[0] to C[3] need 12 products, but only 6 different inputs: A[0] to A[5].</text>
</svg>
<figcaption>Each output needs a window of K inputs, and the next output needs almost the same ones. The longer W is, the more often each input is used.</figcaption></figure>

## Arguments

| Name | Type           | Shape       | Role   |
| ---- | -------------- | ----------- | ------ |
| `A`  | `const float*` | `N`         | input  |
| `W`  | `const float*` | `K`         | input  |
| `C`  | `float*`       | `N - K + 1` | output |
| `N`  | `int`          |             | size   |
| `K`  | `int`          |             | size   |

`N >= K >= 1`.

## Formula

```
C[i] = sum over k in [0, K) of A[i + k] * W[k]    for i in [0, N - K + 1)
```

`W` is not flipped. This is what deep learning libraries call convolution (strictly, cross-correlation).

## How to think about it

Every output is independent: it is a dot product of `W` with a window of `A`. One thread per output is a correct start.

Neighbouring windows overlap. Output `i` and output `i + 1` share `K - 1` inputs, so each element of `A` is used by `K` different threads. Every thread also reads all of `W`. In the naive version each thread loads `2K` values from global memory for `K` multiply-adds.

The benchmark uses `K = 7` and `N` around 17 million, which is little arithmetic per byte. Each element of `A` should come from DRAM about once. The repeats can come from the cache, from shared memory or from registers. Bench the simplest version first: the cache may already do more than you expect. Then ask which of the other two removes loads, and which only moves them.

## In an interview

Asked to see whether you reuse neighbouring loads through shared memory instead of reading each input K times.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- How big is the halo for a kernel of width K, and who loads it?
- Put the filter in constant memory. Why does that help when every thread reads the same weight?
- How does the arithmetic intensity change as K grows?
