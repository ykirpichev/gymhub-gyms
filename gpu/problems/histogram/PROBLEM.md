# Histogram

**Level:** medium   **Teaches:** atomic operations, contention, per-block shared-memory histograms

**Course:** read [Parallel patterns](#/gym/cuda/patterns_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Count how often each value appears. `A` holds `N` whole numbers between 0 and `bins - 1`, stored as floats. For every value `b`, write to `counts[b]` how many elements of `A` are equal to `b`.

The difficulty is that many threads want to add 1 to the same counter at the same moment.

> [!WARNING]
> `counts` starts out filled with NaN, not zeros. Set it to zero before you count, for example with `cudaMemset(counts, 0, bins * sizeof(float))`.

## Example

```
A      = [0, 1, 1,   3, 1, 0]        bins = 4
counts = [2, 3, 0, 1]

two blocks of 3 threads, each with a private histogram:
block 0 sees 0, 1, 1:    [1, 2, 0, 0]
block 1 sees 3, 1, 0:    [1, 1, 0, 1]
added together:          [2, 3, 0, 1]
```

Value 2 never appears, so `counts[2]` is 0. It must still be written.

<figure class="diagram"><svg viewBox="0 0 680 236" width="680" role="img" aria-label="Two blocks count privately and then merge">
<text x="40" y="18" class="d-text" text-anchor="start">block 0 reads</text>
<rect x="40" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="58.0" y="45.0" class="d-text" text-anchor="middle">0</text>
<rect x="76" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="94.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="112" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="130.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="148" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="166.0" y="45.0" class="d-text" text-anchor="middle">1</text>
<rect x="184" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="202.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="220" y="28" width="36" height="26" rx="0" class="d-a"/>
<text x="238.0" y="45.0" class="d-text" text-anchor="middle">0</text>
<path d="M148,58 L148,86" class="d-line" marker-end="url(#d-arrow)"/>
<text x="158" y="77" class="d-muted" text-anchor="start">atomics in shared memory</text>
<rect x="40" y="92" width="54" height="26" rx="0" class="d-a"/>
<text x="67.0" y="109.0" class="d-text" text-anchor="middle">2</text>
<rect x="94" y="92" width="54" height="26" rx="0" class="d-a"/>
<text x="121.0" y="109.0" class="d-text" text-anchor="middle">1</text>
<rect x="148" y="92" width="54" height="26" rx="0" class="d-a"/>
<text x="175.0" y="109.0" class="d-text" text-anchor="middle">3</text>
<rect x="202" y="92" width="54" height="26" rx="0" class="d-a"/>
<text x="229.0" y="109.0" class="d-text" text-anchor="middle">0</text>
<path d="M148,122 L250,168" class="d-line" marker-end="url(#d-arrow)"/>
<text x="380" y="18" class="d-text" text-anchor="start">block 1 reads</text>
<rect x="380" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="398.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="416" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="434.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="452" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="470.0" y="45.0" class="d-text" text-anchor="middle">3</text>
<rect x="488" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="506.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<rect x="524" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="542.0" y="45.0" class="d-text" text-anchor="middle">1</text>
<rect x="560" y="28" width="36" height="26" rx="0" class="d-b"/>
<text x="578.0" y="45.0" class="d-text" text-anchor="middle">2</text>
<path d="M488,58 L488,86" class="d-line" marker-end="url(#d-arrow)"/>
<text x="498" y="77" class="d-muted" text-anchor="start">atomics in shared memory</text>
<rect x="380" y="92" width="54" height="26" rx="0" class="d-b"/>
<text x="407.0" y="109.0" class="d-text" text-anchor="middle">0</text>
<rect x="434" y="92" width="54" height="26" rx="0" class="d-b"/>
<text x="461.0" y="109.0" class="d-text" text-anchor="middle">1</text>
<rect x="488" y="92" width="54" height="26" rx="0" class="d-b"/>
<text x="515.0" y="109.0" class="d-text" text-anchor="middle">4</text>
<rect x="542" y="92" width="54" height="26" rx="0" class="d-b"/>
<text x="569.0" y="109.0" class="d-text" text-anchor="middle">1</text>
<path d="M488,122 L430,168" class="d-line" marker-end="url(#d-arrow)"/>
<text x="340" y="152" class="d-muted" text-anchor="middle">one global atomic per bin</text>
<text x="224" y="193" class="d-text" text-anchor="end">counts</text>
<rect x="232" y="174" width="54" height="26" rx="0" class="d-box"/>
<text x="259.0" y="191.0" class="d-text" text-anchor="middle">2</text>
<text x="259" y="218" class="d-muted" text-anchor="middle">bin 0</text>
<rect x="286" y="174" width="54" height="26" rx="0" class="d-box"/>
<text x="313.0" y="191.0" class="d-text" text-anchor="middle">2</text>
<text x="313" y="218" class="d-muted" text-anchor="middle">bin 1</text>
<rect x="340" y="174" width="54" height="26" rx="0" class="d-box"/>
<text x="367.0" y="191.0" class="d-text" text-anchor="middle">7</text>
<text x="367" y="218" class="d-muted" text-anchor="middle">bin 2</text>
<rect x="394" y="174" width="54" height="26" rx="0" class="d-box"/>
<text x="421.0" y="191.0" class="d-text" text-anchor="middle">1</text>
<text x="421" y="218" class="d-muted" text-anchor="middle">bin 3</text>
</svg>
<figcaption>Twelve values, and bin 2 is popular. Counting straight into counts would queue seven atomic adds on that one address. Here it gets two.</figcaption></figure>

## Arguments

| Name     | Type           | Shape  | Role   |
| -------- | -------------- | ------ | ------ |
| `A`      | `const float*` | `N`    | input  |
| `counts` | `float*`       | `bins` | output |
| `N`      | `int`          |        | size   |
| `bins`   | `int`          |        | size   |

`bins` is at most 1024, so a whole histogram fits in shared memory. Counts must be exact: the test uses zero tolerance. Every count stays below 2^24, so float32 holds it exactly.

## Formula

```
counts[b] = number of i in [0, N) with A[i] == b
```

Read the bin with `int b = (int)A[i];`.

## How to think about it

One thread per element is the natural split. The problem is the write: many threads want to add 1 to the same bin at the same time. A plain `counts[b] += 1` loses updates, because two threads can read the old value before either writes. `atomicAdd(&counts[b], 1.0f)` makes each add indivisible, and it is correct.

It is also slow when many threads hit the same few bins, because the adds to one address happen one after another. The fix is to keep a private histogram per block in shared memory, where atomics are cheap, and then add each block's histogram to the global one once at the end.

## In an interview

Tests atomics and contention: what happens when many threads add to the same bin.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why is a histogram of mostly-equal values much slower than one of uniform values?
- Privatize the histogram per block in shared memory. When does it stop fitting?
- Are floating-point atomic sums deterministic? What about integer counts?
