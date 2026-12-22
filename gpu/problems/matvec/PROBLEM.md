# Matrix-vector multiply

**Level:** medium   **Teaches:** one warp or block per row, reductions, memory-bound GEMV

**Course:** read [Parallel patterns](#/gym/cuda/patterns_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Multiply a matrix by a vector: `y = A x`. Each output is one row of `A` multiplied element by element with `x` and added up. A language model that generates one token at a time spends most of its time in this operation.

There is one output per row, but each row can hold thousands of numbers. So the question is how several threads share one row.

## Example

```
A = [[1, 2, 3],
     [4, 5, 6]]     M = 2, K = 3
x = [1, 0, -1]

y[0] = 1*1 + 2*0 + 3*(-1) = -2
y[1] = 4*1 + 5*0 + 6*(-1) = -2
y = [-2, -2]
```

If three threads share row 0, they compute the products `1`, `0` and `-3` side by side, reading three neighbouring numbers of `A`. Then they add their products to get `-2`.

<figure class="diagram"><svg viewBox="0 0 680 250" width="680" role="img" aria-label="One step of a warp: one thread per row against one warp per row">
<text x="194" y="18" class="d-text" text-anchor="middle">one thread per row</text>
<rect x="66" y="32" width="32" height="28" rx="0" class="d-a"/>
<rect x="98" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="130" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="162" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="194" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="226" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="258" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="290" y="32" width="32" height="28" rx="0" class="d-box"/>
<text x="58" y="50" class="d-muted" text-anchor="end">row 0</text>
<rect x="66" y="60" width="32" height="28" rx="0" class="d-a"/>
<rect x="98" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="130" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="162" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="194" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="226" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="258" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="290" y="60" width="32" height="28" rx="0" class="d-box"/>
<text x="58" y="78" class="d-muted" text-anchor="end">row 1</text>
<rect x="66" y="88" width="32" height="28" rx="0" class="d-a"/>
<rect x="98" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="130" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="162" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="194" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="226" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="258" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="290" y="88" width="32" height="28" rx="0" class="d-box"/>
<text x="58" y="106" class="d-muted" text-anchor="end">row 2</text>
<rect x="66" y="116" width="32" height="28" rx="0" class="d-a"/>
<rect x="98" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="130" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="162" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="194" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="226" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="258" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="290" y="116" width="32" height="28" rx="0" class="d-box"/>
<text x="58" y="134" class="d-muted" text-anchor="end">row 3</text>
<text x="82" y="50" class="d-text" text-anchor="middle">0</text>
<text x="82" y="78" class="d-text" text-anchor="middle">1</text>
<text x="82" y="106" class="d-text" text-anchor="middle">2</text>
<text x="82" y="134" class="d-text" text-anchor="middle">3</text>
<text x="538" y="18" class="d-text" text-anchor="middle">four lanes on one row</text>
<rect x="410" y="32" width="32" height="28" rx="0" class="d-a"/>
<rect x="442" y="32" width="32" height="28" rx="0" class="d-a"/>
<rect x="474" y="32" width="32" height="28" rx="0" class="d-a"/>
<rect x="506" y="32" width="32" height="28" rx="0" class="d-a"/>
<rect x="538" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="570" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="602" y="32" width="32" height="28" rx="0" class="d-box"/>
<rect x="634" y="32" width="32" height="28" rx="0" class="d-box"/>
<text x="402" y="50" class="d-muted" text-anchor="end">row 0</text>
<rect x="410" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="442" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="474" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="506" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="538" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="570" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="602" y="60" width="32" height="28" rx="0" class="d-box"/>
<rect x="634" y="60" width="32" height="28" rx="0" class="d-box"/>
<text x="402" y="78" class="d-muted" text-anchor="end">row 1</text>
<rect x="410" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="442" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="474" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="506" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="538" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="570" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="602" y="88" width="32" height="28" rx="0" class="d-box"/>
<rect x="634" y="88" width="32" height="28" rx="0" class="d-box"/>
<text x="402" y="106" class="d-muted" text-anchor="end">row 2</text>
<rect x="410" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="442" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="474" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="506" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="538" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="570" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="602" y="116" width="32" height="28" rx="0" class="d-box"/>
<rect x="634" y="116" width="32" height="28" rx="0" class="d-box"/>
<text x="402" y="134" class="d-muted" text-anchor="end">row 3</text>
<text x="426" y="50" class="d-text" text-anchor="middle">0</text>
<text x="458" y="50" class="d-text" text-anchor="middle">1</text>
<text x="490" y="50" class="d-text" text-anchor="middle">2</text>
<text x="522" y="50" class="d-text" text-anchor="middle">3</text>
<text x="20" y="178" class="d-text" text-anchor="start">The same two steps in memory, where row 1 follows row 0:</text>
<rect x="20" y="190" width="20" height="20" rx="0" class="d-a"/>
<rect x="40" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="60" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="80" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="100" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="120" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="140" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="160" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="180" y="190" width="20" height="20" rx="0" class="d-a"/>
<rect x="200" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="220" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="240" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="260" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="280" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="300" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="320" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="340" y="190" width="20" height="20" rx="0" class="d-a"/>
<rect x="360" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="380" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="400" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="420" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="440" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="460" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="480" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="500" y="190" width="20" height="20" rx="0" class="d-a"/>
<rect x="520" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="540" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="560" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="580" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="600" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="620" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="640" y="190" width="20" height="20" rx="0" class="d-box"/>
<rect x="20" y="220" width="20" height="20" rx="0" class="d-a"/>
<rect x="40" y="220" width="20" height="20" rx="0" class="d-a"/>
<rect x="60" y="220" width="20" height="20" rx="0" class="d-a"/>
<rect x="80" y="220" width="20" height="20" rx="0" class="d-a"/>
<rect x="100" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="120" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="140" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="160" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="180" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="200" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="220" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="240" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="260" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="280" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="300" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="320" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="340" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="360" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="380" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="400" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="420" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="440" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="460" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="480" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="500" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="520" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="540" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="560" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="580" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="600" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="620" y="220" width="20" height="20" rx="0" class="d-box"/>
<rect x="640" y="220" width="20" height="20" rx="0" class="d-box"/>
</svg>
<figcaption>A small warp of four lanes, and rows of eight values. The numbers are the lanes. On the left the four loads are a whole row apart. On the right they are neighbours, and one request brings all of them.</figcaption></figure>

## Arguments

| Name | Type           | Shape   | Role   |
| ---- | -------------- | ------- | ------ |
| `A`  | `const float*` | `M × K` | input  |
| `x`  | `const float*` | `K`     | input  |
| `y`  | `float*`       | `M`     | output |
| `M`  | `int`          |         | size   |
| `K`  | `int`          |         | size   |

`A` is row-major. Element `(r, k)` is at `A[r * K + k]`.

## Formula

```
y[r] = sum over k of A[r, k] * x[k]    for r = 0 .. M-1
```

## How to think about it

Every element of `A` is used exactly once, so the kernel cannot reuse it. The time is set by how fast you can stream `M * K` floats from memory. The arithmetic is only 2 flops per 4 bytes. That makes matvec memory-bound, unlike matmul.

One thread per row is correct, but it reads memory badly: neighbouring threads read addresses `K` floats apart, so a warp's loads are not coalesced. Turn it around. Let a group of threads share one row, walk along it together so their loads are consecutive, and then add up their partial sums. A warp of 32 threads per row is a good group size. `x` is small and read by every row, so it stays in cache.

## In an interview

Matrix-vector product is memory-bound: the matrix is read once. Asked to see whether you map warps to rows for coalescing.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- One thread per row or one warp per row? Which loads coalesce in a row-major matrix?
- Why is LLM decoding at batch size 1 essentially a sequence of matvecs, and what bounds its speed?
- How would the kernel change for a column-major matrix?
