# Lesson: divide and conquer, and randomized algorithms

Merge sort already showed the pattern: split the input, solve the parts recursively, combine the answers. This deep
dive uses it where the combine step needs an idea, and adds randomness where a lucky choice is likely enough to be
the plan.

## The pattern and its cost

A divide-and-conquer algorithm makes `a` recursive calls on inputs of size `n / b` and spends `O(n^d)` outside them:
`T(n) = a · T(n / b) + O(n^d)`. The **master method** reads the answer off the three numbers:

| Case          | Result             | Example                                                   |
| ------------- | ------------------ | --------------------------------------------------------- |
| `a = b^d`     | `O(n^d log n)`     | merge sort, closest pair: `a = 2, b = 2, d = 1`           |
| `a < b^d`     | `O(n^d)`           | the combine step dominates                                |
| `a > b^d`     | `O(n^(log_b a))`   | Karatsuba: `a = 3, b = 2, d = 1`, so `O(n^1.585)`         |

Think of the recursion tree: level `j` has `a^j` calls of size `n / b^j`. Whether the work per level shrinks, stays
equal or grows decides which end of the tree dominates.

## Fewer subproblems: Karatsuba

Multiplying two `n`-digit numbers by splitting each in half needs four half-size products, which is still `O(n²)`.
Karatsuba notices that the middle term `x1·y0 + x0·y1` equals `(x0 + x1)(y0 + y1) − x1·y1 − x0·y0`, so **three**
products suffice, and the master method gives `O(n^log₂3)`. Strassen's matrix multiplication plays the same trick
with 7 products instead of 8.

## A smarter combine: closest pair

Split points by x; the closest pair is on the left, on the right, or crosses the line. With `d` the best distance from
either side, only points within `d` of the line matter, and sorted by y each one needs comparing with only a handful
of the next ones. A linear combine keeps the total at `O(n log n)`.

## Random choices

**Quickselect** partitions around a pivot and recurses into the side that holds the answer. A bad pivot costs
`O(n)` and shrinks the problem by one; a pivot in the middle half (probability 1/2) shrinks it by a quarter. So with a
random pivot the expected total is a geometric series, `O(n)`. The analysis is over the algorithm's coin flips, not
over the input: no input is bad for it, only unlucky runs, and they are rare.

**Karger's contraction** finds a minimum cut by merging the two ends of a random edge until two super-nodes remain.
The fewer edges a cut has, the less likely contraction is to hit one of them, so a fixed minimum cut survives with
probability at least `2 / (n(n − 1))`. That is small, but repeating `n² ln n` times makes failure unlikely: a
**Monte Carlo** algorithm (may be wrong, with small probability), whereas randomized quicksort is **Las Vegas**
(always right, the time is random). The exercise asks for an exact answer, so it uses Stoer-Wagner, a deterministic
cousin built on the same "merging two nodes keeps every other cut" idea.

```mermaid
flowchart LR
    A["problem of size n"] --> B["a subproblems of size n/b"]
    B --> C["combine: O(n^d)"]
    C --> D["T(n) from the master method"]
```

## In ML systems

Big-integer and polynomial multiplication (cryptography, checksums, and the FFT-based convolutions behind fast long
convolutions), percentiles of huge latency logs without sorting, spatial deduplication of embeddings, and finding the
weakest set of links in a cluster network before it fails.

## Exercises in this track

[The p99 latency without sorting](#/gym/algo/kth_smallest),
[Multiply numbers too big for a register](#/gym/algo/big_multiply),
[The two closest base stations](#/gym/algo/closest_pair_2d) and
[The weakest split of a cluster network](#/gym/algo/global_min_cut). Merge sort's own exercise,
[counting inversions](#/gym/algo/count_inversions), is in the sorting track.

## Further reading

- Tim Roughgarden, *Algorithms Illuminated*, parts 1 and 2 (divide and conquer, the master method, randomized
  selection, Karger's algorithm): [algorithmsilluminated.org](https://www.algorithmsilluminated.org/). The same
  material is taught in his [Algorithms Specialization](https://www.coursera.org/specializations/algorithms) on
  Coursera (Stanford).
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, sections 2.2–2.3 (mergesort, quicksort, selection):
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/), taught in
  [Algorithms, Part I](https://www.coursera.org/learn/algorithms-part1) on Coursera (Princeton).
- Jeff Erickson, *Algorithms*, chapter 1 (recursion) and the notes on randomized algorithms:
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Stoer and Wagner, [A simple min-cut algorithm](https://doi.org/10.1145/263867.263872) (JACM 1997).
- The exercises here are our own, not those courses' assignments.
