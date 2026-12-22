# Sort key-value pairs

**Level:** hard   **Teaches:** LSD radix sort, stable scatter, histograms and scans as building blocks, counting sweeps

**Course:** read [Deep dive: scan, sort and select at scale](#/gym/cuda/scale_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Sort a list of keys, and move a value along with every key, like sorting a table by one column. Write the sorted keys to `keys_out` and their values to `values_out`.

The sort must be **stable**: when two keys are equal, their pairs stay in the order they came in. This is `torch.sort(keys, stable=True)` followed by a gather of the values. It is how a GPU groups tokens by expert, builds sparse matrices, and puts particles into cells.

## Example

```
keys       = [ 5,  2,  7,  2,  0,  5]
values     = [10, 11, 12, 13, 14, 15]

keys_out   = [ 0,  2,  2,  5,  5,  7]
values_out = [14, 11, 13, 10, 15, 12]
```

The two pairs with key 2 keep their order (11 before 13), and so do the two with key 5.

A radix sort works digit by digit, starting with the *last* one. With decimal digits:

```
keys                     21  12  11  22
sorted by last digit     21  11  12  22
sorted by first digit    11  12  21  22
```

After the first pass, 21 still comes before 11, because both end in 1. The second pass keeps the order of equal first digits, and that is why the result is sorted.

## Arguments

| Name         | Type         | Shape | Role   |
| ------------ | ------------ | ----- | ------ |
| `keys`       | `const int*` | `N`   | input  |
| `values`     | `const int*` | `N`   | input  |
| `keys_out`   | `int*`       | `N`   | output |
| `values_out` | `int*`       | `N`   | output |
| `N`          | `int`        |       | size   |

Keys are non-negative (`0 ≤ key < 2³¹`), so they sort the same as unsigned integers. Values are arbitrary 32-bit integers. `N` is any size up to about 17 million.

## Formula

```
order      = the stable ascending order of keys
keys_out   = keys[order]
values_out = values[order]
```

## How to think about it

Because stability is required, the values cannot be an afterthought: every correct output is unique, and an unstable sort fails the check.

A **least-significant-digit radix sort** sorts by the lowest digit first, then the next, and so on. Each pass is stable, so after the pass on digit `p` the pairs are ordered by digits `0 … p`. With 8-bit digits a 31-bit key needs four passes. One pass is three steps you have already written:

1. **Histogram**: count how many keys have each of the 256 digit values (`histogram`).
2. **Scan**: the exclusive prefix sum of the counts is where each digit's bucket starts (`prefix_sum`).
3. **Scatter**: move each pair to the next free slot of its bucket.

Step 3 is where a GPU sort is won or lost. Sequentially it is `out[cursor[d]++] = pair`. In parallel, a pair's slot is its bucket's start, plus the number of pairs with the same digit **in earlier blocks**, plus the number with the same digit **earlier in its own block**. The first term comes from the global scan, the second from a table of per-block histograms scanned along the block axis, the third from a count inside the block (with 256 threads per block, a thread can simply count the matching digits among the threads before it in shared memory, or you can run a small per-digit scan).

Ping-pong between two buffers for keys and two for values. Four passes that each read and write both arrays move the data four times; that count of **sweeps** is what you optimize next: all four histograms can be computed in one initial read, and a pass whose digit is the same for every key (look at its histogram) can be skipped.

## Targets

`gpu-gym bench sort_pairs` prints your memory rate as a share of this GPU's copy peak and the time of the PyTorch reference. The floor used for the rate is one read and one write of the pairs; a four-pass radix sort moves at least four times that, so a rate of 25% of the copy peak would be a perfect four-pass sort.

| Tier | Target |
| ---- | ------ |
| Bronze | Correct and stable on every case |
| Silver | At most 2.5 times the time of the PyTorch reference on the benchmark (2²⁴ pairs) |
| Gold | As fast as the PyTorch reference, or faster |

## In an interview

Radix sort on a GPU tests whether you can compose histogram, scan and scatter, and whether you understand stability.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why must each pass be stable? What breaks if the scatter uses racing `atomicAdd`s on the cursors?
- How many times does your sort read and write the data, and how would you reduce that?
- When would you sort `(key, index)` pairs and gather a large payload at the end instead of moving it every pass?
