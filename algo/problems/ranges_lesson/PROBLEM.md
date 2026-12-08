# Lesson: range data structures

"What is the sum, max or k-th smallest over positions `l..r`?" is one of the most common questions asked of an array,
and the right structure depends on two things: **which operation** you aggregate, and **what changes** between
queries. This track walks up a ladder of structures, each buying a new capability for a bit more code.

## The ladder

| Structure                    | Updates                  | Query                     | Cost per op       |
| ---------------------------- | ------------------------ | ------------------------- | ----------------- |
| prefix sums                  | none                     | sum                       | `O(1)`            |
| sparse table                 | none                     | min, max, gcd (idempotent) | `O(1)`, `O(n log n)` build |
| Fenwick tree                 | point add                | prefix sum, k-th by sum   | `O(log n)`        |
| segment tree                 | point set                | any associative op        | `O(log n)`        |
| segment tree + lazy tags     | range add/assign         | any op the tag composes with | `O(log n)`     |
| persistent segment tree      | new version per update   | any version, version differences | `O(log n)` |
| implicit treap               | insert, delete, reverse, cut and paste | range aggregates | `O(log n)` expected |

## Static data: precompute

If nothing changes, precompute. Prefix sums give range sums by subtraction. A **sparse table** stores the answer for
every power-of-two window; any range is two overlapping windows, which is harmless for `min` and `max`.

## Point updates: Fenwick and segment trees

A **Fenwick tree** stores at index `i` the sum of the `lowbit(i)` elements ending there. Prefix queries and updates
each touch `O(log n)` slots, and descending the implicit tree finds "the first prefix that reaches `k`" in one pass.

A **segment tree** stores an aggregate per node of a balanced binary split of `[0, n)`. Any range is a union of
`O(log n)` nodes. It works for any **associative** operation (sum, min, max, matrix product, "max subarray" with a
four-field node), which makes it the general-purpose tool.

## Range updates: lazy propagation

A range update covering a whole node updates that node's aggregate directly and leaves a **tag** for its children.
Tags are pushed down only when a later operation needs to look inside. This requires that you can apply a tag to an
aggregate without seeing the elements (`max + x`, `sum + x·len`) and compose two tags.

```mermaid
flowchart TB
  r["[0,7] max 9 · tag +2"] --> a["[0,3] (stale until pushed)"]
  r --> b["[4,7] (stale until pushed)"]
```

## Versions and sequences

**Persistence by path copying**: an update copies only the `O(log n)` nodes on one root-to-leaf path and shares the
rest. Keep one root per version; subtract versions to query a window (the `k`-th smallest in `l..r`).

A **treap** is a binary search tree with random heap priorities, balanced in expectation. Keyed implicitly by
position, `split` and `merge` turn it into an editable sequence: insert, delete, reverse a range, move a block.

## In ML systems

Range totals over shards and token counts (Fenwick), peak memory or latency in any window of a recorded trace (sparse
table), reservation calendars (lazy segment trees), percentiles of arbitrary trace slices (persistent trees), and
editable token sequences in data augmentation and text editors (treaps, ropes).

## Exercises in this track

[Shard load with a Fenwick tree](#/gym/algo/shard_load_fenwick),
[Peak memory in any window](#/gym/algo/window_peak_sparse_table),
[GPU reservation calendar](#/gym/algo/gpu_calendar_lazy),
[Percentiles of any window](#/gym/algo/window_percentile_persistent) and
[A token sequence editor](#/gym/algo/token_editor_treap). In two dimensions,
[Route each request to the nearest edge node](#/gym/algo/nearest_neighbors_2d) builds a kd-tree: split by x, then
y, and skip any half-plane farther away than the best answer so far.

## Further reading

- CP-Algorithms: [Fenwick tree](https://cp-algorithms.com/data_structures/fenwick.html),
  [sparse table](https://cp-algorithms.com/data_structures/sparse-table.html),
  [segment tree](https://cp-algorithms.com/data_structures/segment_tree.html) (including lazy propagation and
  persistence) and [treap](https://cp-algorithms.com/data_structures/treap.html).
- Peter Fenwick, [A New Data Structure for Cumulative Frequency Tables](https://doi.org/10.1002/spe.4380240306),
  Software: Practice and Experience, 1994.
- MIT 6.851 *Advanced Data Structures* (Erik Demaine), lectures on persistence and dynamic optimality:
  [ocw.mit.edu](https://ocw.mit.edu/courses/6-851-advanced-data-structures-spring-2012/).
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, chapter 3 (symbol tables, balanced search trees) and
  the geometric applications of search trees (kd-trees): [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/), taught in
  [Algorithms, Part I](https://www.coursera.org/learn/algorithms-part1) on Coursera (Princeton).
