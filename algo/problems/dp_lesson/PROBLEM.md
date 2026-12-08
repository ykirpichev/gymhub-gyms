# Lesson: dynamic programming

Dynamic programming solves a problem by solving smaller versions of it **once each** and combining the answers. It
applies when the problem has **optimal substructure** (the best answer is built from best answers to subproblems) and
**overlapping subproblems** (the same subproblem is needed many times). Recursion without memory recomputes them
exponentially often; a table computes each once.

## Three decisions

1. **State.** What do you need to know to finish the job from here? For edit distance: "how many characters of each
   string are already handled" (`i, j`). For knapsack: "which items are considered, how much capacity is left".
2. **Transition.** How does a state's answer depend on smaller states? Edit distance:
   `d[i][j] = min(d[i−1][j] + 1, d[i][j−1] + 1, d[i−1][j−1] + (a[i] ≠ b[j]))`.
3. **Order.** Evaluate states so that every dependency is ready: increasing `i`, then `j`. On a DAG of states any
   topological order works.

```mermaid
flowchart LR
  A["d[i-1][j-1]"] -- "replace or match" --> D["d[i][j]"]
  B["d[i-1][j]"] -- "delete" --> D
  C["d[i][j-1]"] -- "insert" --> D
```

Top-down (recursion plus `functools.cache`) and bottom-up (loops over a table) compute the same thing. Bottom-up
avoids Python's recursion limit and makes memory savings visible.

## Saving memory: rolling rows

If row `i` depends only on row `i − 1`, keep two rows, or even one. The 0/1 knapsack keeps a single array over
capacities and iterates capacities **downwards** so that each item is used at most once (upwards would allow reuse:
that is the unbounded knapsack). Edit distance needs `O(min(n, m))` memory this way, unless you also want the edit
script.

## When the table is too big: smarter states

The longest increasing subsequence has an `O(n²)` DP (`best[i]` = the longest ending at `i`). **Patience sorting**
keeps instead, for each length `L`, the smallest possible tail of an increasing subsequence of length `L`. Those tails
are sorted, so each new element finds its place by binary search: `O(n log n)`. Changing what the state stores is
often the step from "correct" to "fast enough".

| Problem                         | State                         | Cost             |
| ------------------------------- | ----------------------------- | ---------------- |
| edit distance                   | prefix lengths `(i, j)`       | `O(nm)` time     |
| 0/1 knapsack                    | capacity, items so far        | `O(nW)` time     |
| longest increasing subsequence  | smallest tail per length      | `O(n log n)`     |

## In ML systems

Edit distance is word error rate in speech recognition and a staple of text-data cleaning. Sequence alignment (CTC,
dynamic time warping) is DP over two sequences. The Viterbi algorithm decodes HMMs and CRFs. Knapsack is choosing
which tensors to keep in memory and which to recompute (activation checkpointing) under a byte budget.

## Exercises in this track

[Edit distance](#/gym/algo/edit_distance), [Longest increasing subsequence](#/gym/algo/longest_increasing_subsequence),
[Checkpoints along a pipeline](#/gym/algo/path_independent_set) (recovering the choice from the table),
[Longest chain of improving checkpoints](#/gym/algo/checkpoint_chain), [0/1 knapsack](#/gym/algo/knapsack),
[A lookup tree shaped by traffic](#/gym/algo/optimal_bst) (DP over intervals) and
[One trip through every data centre](#/gym/algo/tsp_tour) (DP over subsets, the travelling salesman). Two
deep-dive exercises use DP on graphs: [counting routes through a DAG](#/gym/algo/dag_path_count) and
[rerooting a tree](#/gym/algo/distance_sums).

## Further reading

- CP-Algorithms, [introduction to dynamic programming](https://cp-algorithms.com/dynamic_programming/intro-to-dp.html),
  [knapsack](https://cp-algorithms.com/dynamic_programming/knapsack.html) and
  [longest increasing subsequence](https://cp-algorithms.com/sequences/longest_increasing_subsequence.html).
- Jeff Erickson, *Algorithms*, chapter 3 (dynamic programming):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Tim Roughgarden, *Algorithms Illuminated*, parts 3 and 4 (weighted independent set, knapsack, optimal binary
  search trees, the travelling salesman): [algorithmsilluminated.org](https://www.algorithmsilluminated.org/).
- Aldous and Diaconis, [Longest increasing subsequences: from patience sorting to the Baik–Deift–Johansson theorem](https://doi.org/10.1090/S0273-0979-99-00796-X).
