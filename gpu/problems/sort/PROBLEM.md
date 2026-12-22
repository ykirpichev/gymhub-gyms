# Sort

**Level:** hard   **Teaches:** bitonic sorting networks, shared-memory sorts, radix sort from histograms and scans

**Course:** read [Deep dive: scan, sort and select at scale](#/gym/cuda/scale_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Write the values of `A` to `B` from smallest to largest. This is `torch.sort(A).values`.

The sorting algorithms you know from a CPU decide what to do next by looking at the data, which is hard to split between thousands of threads. GPUs use methods where the steps are fixed in advance. You will write one of them, and the text below explains the two most common.

## Example

```
A = [3, -1, 2.5, 0, -7, 2.5]
B = [-7, -1, 0, 2.5, 2.5, 3]
```

A bitonic sort of the first four values. Every step compares fixed pairs of positions, whatever the data is:

| Step | Pairs of positions | Result |
| ---- | ------------------ | ------ |
| start |  | `[3, -1, 2.5, 0]` |
| 1 | (0, 1) small first, (2, 3) large first | `[-1, 3, 2.5, 0]` |
| 2 | (0, 2) and (1, 3), small first | `[-1, 0, 2.5, 3]` |
| 3 | (0, 1) and (2, 3), small first | `[-1, 0, 2.5, 3]` |

## Arguments

| Name | Type           | Shape | Role   |
| ---- | -------------- | ----- | ------ |
| `A`  | `const float*` | `N`   | input  |
| `B`  | `float*`       | `N`   | output |
| `N`  | `int`          |       | size   |

`N` is any size up to 16 million and need not be a power of two. Values can repeat. There are no `NaN`s.

## Formula

```
B = A sorted so that B[0] <= B[1] <= ... <= B[N - 1]
```

## How to think about it

A GPU sort cannot be a quicksort: the work must be split into many independent, equal pieces. Two families do that.

A **bitonic sort** is a fixed network of compare-and-swap steps. For a power-of-two size `n`, it runs `log2(n) * (log2(n) + 1) / 2` stages, and in every stage each of `n / 2` threads compares two elements at a known distance and swaps them if they are in the wrong order. No step depends on the data, so it maps directly to threads. Sizes that are not a power of two can be padded with `+inf`. Stages whose distance is small fit inside one block and can run in shared memory with `__syncthreads()` between them, which saves most of the global memory traffic.

<figure class="diagram"><svg viewBox="0 0 680 300" width="680" role="img" aria-label="A bitonic sort of eight values: six steps of compare and swap">
<rect x="20" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="56.0" class="d-text" text-anchor="middle">3</text>
<rect x="20" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="86.0" class="d-text" text-anchor="middle">7</text>
<rect x="20" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="116.0" class="d-text" text-anchor="middle">4</text>
<rect x="20" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="146.0" class="d-text" text-anchor="middle">8</text>
<rect x="20" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="176.0" class="d-text" text-anchor="middle">6</text>
<rect x="20" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="206.0" class="d-text" text-anchor="middle">2</text>
<rect x="20" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="236.0" class="d-text" text-anchor="middle">1</text>
<rect x="20" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="34.0" y="266.0" class="d-text" text-anchor="middle">5</text>
<path d="M56,52 L56,82" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M56,142 L56,112" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M56,172 L56,202" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M56,262 L56,232" class="d-line" marker-end="url(#d-arrow)"/>
<text x="70" y="16" class="d-text" text-anchor="middle">step 1</text>
<text x="70" y="32" class="d-muted" text-anchor="middle">stride 1</text>
<rect x="120" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="56.0" class="d-text" text-anchor="middle">3</text>
<rect x="120" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="86.0" class="d-text" text-anchor="middle">7</text>
<rect x="120" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="116.0" class="d-text" text-anchor="middle">8</text>
<rect x="120" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="146.0" class="d-text" text-anchor="middle">4</text>
<rect x="120" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="176.0" class="d-text" text-anchor="middle">2</text>
<rect x="120" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="206.0" class="d-text" text-anchor="middle">6</text>
<rect x="120" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="236.0" class="d-text" text-anchor="middle">5</text>
<rect x="120" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="134.0" y="266.0" class="d-text" text-anchor="middle">1</text>
<text x="84.0" y="288" class="d-muted" text-anchor="middle">runs of 2</text>
<path d="M156,52 L156,112" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M168,82 L168,142" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M156,232 L156,172" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M168,262 L168,202" class="d-line" marker-end="url(#d-arrow)"/>
<text x="170" y="16" class="d-text" text-anchor="middle">step 2</text>
<text x="170" y="32" class="d-muted" text-anchor="middle">stride 2</text>
<rect x="220" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="56.0" class="d-text" text-anchor="middle">3</text>
<rect x="220" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="86.0" class="d-text" text-anchor="middle">4</text>
<rect x="220" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="116.0" class="d-text" text-anchor="middle">8</text>
<rect x="220" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="146.0" class="d-text" text-anchor="middle">7</text>
<rect x="220" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="176.0" class="d-text" text-anchor="middle">5</text>
<rect x="220" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="206.0" class="d-text" text-anchor="middle">6</text>
<rect x="220" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="236.0" class="d-text" text-anchor="middle">2</text>
<rect x="220" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="234.0" y="266.0" class="d-text" text-anchor="middle">1</text>
<path d="M256,52 L256,82" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M256,112 L256,142" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M256,202 L256,172" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M256,262 L256,232" class="d-line" marker-end="url(#d-arrow)"/>
<text x="270" y="16" class="d-text" text-anchor="middle">step 3</text>
<text x="270" y="32" class="d-muted" text-anchor="middle">stride 1</text>
<rect x="320" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="56.0" class="d-text" text-anchor="middle">3</text>
<rect x="320" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="86.0" class="d-text" text-anchor="middle">4</text>
<rect x="320" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="116.0" class="d-text" text-anchor="middle">7</text>
<rect x="320" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="146.0" class="d-text" text-anchor="middle">8</text>
<rect x="320" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="176.0" class="d-text" text-anchor="middle">6</text>
<rect x="320" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="206.0" class="d-text" text-anchor="middle">5</text>
<rect x="320" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="236.0" class="d-text" text-anchor="middle">2</text>
<rect x="320" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="334.0" y="266.0" class="d-text" text-anchor="middle">1</text>
<text x="234.0" y="288" class="d-muted" text-anchor="middle">runs of 4</text>
<path d="M356,52 L356,172" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M368,82 L368,202" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M380,112 L380,232" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M392,142 L392,262" class="d-line" marker-end="url(#d-arrow)"/>
<text x="370" y="16" class="d-text" text-anchor="middle">step 4</text>
<text x="370" y="32" class="d-muted" text-anchor="middle">stride 4</text>
<rect x="420" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="56.0" class="d-text" text-anchor="middle">3</text>
<rect x="420" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="86.0" class="d-text" text-anchor="middle">4</text>
<rect x="420" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="116.0" class="d-text" text-anchor="middle">2</text>
<rect x="420" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="146.0" class="d-text" text-anchor="middle">1</text>
<rect x="420" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="176.0" class="d-text" text-anchor="middle">6</text>
<rect x="420" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="206.0" class="d-text" text-anchor="middle">5</text>
<rect x="420" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="236.0" class="d-text" text-anchor="middle">7</text>
<rect x="420" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="434.0" y="266.0" class="d-text" text-anchor="middle">8</text>
<path d="M456,52 L456,112" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M468,82 L468,142" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M456,172 L456,232" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M468,202 L468,262" class="d-line" marker-end="url(#d-arrow)"/>
<text x="470" y="16" class="d-text" text-anchor="middle">step 5</text>
<text x="470" y="32" class="d-muted" text-anchor="middle">stride 2</text>
<rect x="520" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="56.0" class="d-text" text-anchor="middle">2</text>
<rect x="520" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="86.0" class="d-text" text-anchor="middle">1</text>
<rect x="520" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="116.0" class="d-text" text-anchor="middle">3</text>
<rect x="520" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="146.0" class="d-text" text-anchor="middle">4</text>
<rect x="520" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="176.0" class="d-text" text-anchor="middle">6</text>
<rect x="520" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="206.0" class="d-text" text-anchor="middle">5</text>
<rect x="520" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="236.0" class="d-text" text-anchor="middle">7</text>
<rect x="520" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="534.0" y="266.0" class="d-text" text-anchor="middle">8</text>
<path d="M556,52 L556,82" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M556,112 L556,142" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M556,172 L556,202" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M556,232 L556,262" class="d-line" marker-end="url(#d-arrow)"/>
<text x="570" y="16" class="d-text" text-anchor="middle">step 6</text>
<text x="570" y="32" class="d-muted" text-anchor="middle">stride 1</text>
<rect x="620" y="41" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="56.0" class="d-text" text-anchor="middle">1</text>
<rect x="620" y="71" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="86.0" class="d-text" text-anchor="middle">2</text>
<rect x="620" y="101" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="116.0" class="d-text" text-anchor="middle">3</text>
<rect x="620" y="131" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="146.0" class="d-text" text-anchor="middle">4</text>
<rect x="620" y="161" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="176.0" class="d-text" text-anchor="middle">5</text>
<rect x="620" y="191" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="206.0" class="d-text" text-anchor="middle">6</text>
<rect x="620" y="221" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="236.0" class="d-text" text-anchor="middle">7</text>
<rect x="620" y="251" width="28" height="22" rx="0" class="d-box"/>
<text x="634.0" y="266.0" class="d-text" text-anchor="middle">8</text>
<text x="484.0" y="288" class="d-muted" text-anchor="middle">runs of 8</text>
</svg>
<figcaption>Each arrow is one compare and swap, and its head points to the larger value. The pairs depend only on the step, never on the data, so every step can run on all pairs at the same time. After runs of 8, everything is sorted.</figcaption></figure>

A **radix sort** processes the bits of the keys in groups of, say, 8. For each group it counts how many keys fall in each of the 256 buckets (`histogram`), turns the counts into starting offsets (`prefix_sum`), and scatters every key to its bucket's next slot, keeping the order of equal digits. Four passes sort 32-bit keys. Floats sort correctly as unsigned integers after one bit trick: flip all bits of negative numbers and only the sign bit of positive ones.

Bitonic is the simpler one to get right. Radix sort reads and writes the array a fixed number of times and is what libraries use for large `N`.

## In an interview

A classic parallel algorithm question: bitonic sort or radix sort, and their costs.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Bitonic sort does O(n log² n) comparisons. Why use it on a GPU anyway?
- Explain one pass of a radix sort: a histogram, a scan, a scatter.
- Where does sorting appear in model code? (MoE token grouping, top-k and top-p, deduplication.)
