# Lesson: greedy choices and why they work

A **greedy** algorithm makes one choice at a time, always the one that looks best right now, and never revisits it.
When it works it is usually the simplest and fastest solution, often a sort plus one pass. The difficulty is knowing
**when** it works: many natural greedy rules are wrong, and the only way to be sure is a proof.

## The exchange argument

Most greedy proofs follow one pattern:

1. Let `g` be the greedy algorithm's first choice.
2. Take **any** optimal solution `O`. If it does not contain `g`, swap one of its elements for `g`.
3. Show the swap keeps `O` valid and does not make it worse.
4. So some optimal solution starts with `g`. Remove `g` and repeat the argument on the smaller problem.

For interval scheduling, `g` is the job that ends first. Swapping it for the first job of an optimal schedule overlaps
nothing new, because `g` ends no later. That is the whole proof.

## Finding counter-examples

Before proving a rule, try to break it with three or four items. For "most jobs on one machine":

| Rule           | Breaks on                    |
| -------------- | ---------------------------- |
| earliest start | `[0, 10] [1, 2] [3, 4]`      |
| shortest first | `[0, 5] [4, 7] [6, 11]`      |
| earliest end   | never: the exchange argument holds |

## Greedy with a heap

Some greedy algorithms make their choice among items that change over time: "the cheapest job chosen so far", "the two
smallest files". A min-heap gives that item in `O(log n)`, so these run in `O(n log n)`. Huffman coding and scheduling
with deadlines are the classic examples.

## Greedy by reach

Another family scans once, keeping the best frontier so far: the farthest node reachable in `h` hops, the smallest
capacity used. Each step extends the frontier as far as possible. Jump games, gas stations and covering a line with the
fewest intervals all work this way.

## When greedy fails

0/1 knapsack (take the best value per kilogram first) fails when a heavy, valuable item would have fitted exactly;
coin change fails for coin systems like `{1, 3, 4}` and the amount 6. When the locally best choice can block a better
combination later, the problem needs dynamic programming, which considers every choice at each step.

## In ML systems

Packing jobs onto GPUs, admission control in an LLM server (which requests to run before their deadlines), Huffman and
other entropy codes in compression, greedy decoding (and why beam search exists: it is greedy's fix), and greedy
merges in BPE tokenizers.

## Exercises in this track

[Most jobs on one GPU](#/gym/algo/most_jobs),
[Fewest relay hops across a data-center row](#/gym/algo/fewest_hops),
[Most valuable eval jobs before their deadlines](#/gym/algo/deadline_jobs),
[Order the fine-tuning queue](#/gym/algo/weighted_completion) (the ratio rule) and
[Cheapest way to merge checkpoint shards](#/gym/algo/merge_cost).

## Further reading

- Jeff Erickson, *Algorithms*, chapter 4 (greedy algorithms), with the exchange-argument proofs:
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- David Huffman, [A Method for the Construction of Minimum-Redundancy Codes](https://doi.org/10.1109/JRPROC.1952.273898)
  (1952).
- Kleinberg and Tardos, *Algorithm Design*, chapter 4, for interval scheduling and scheduling to minimize lateness.
- Tim Roughgarden, *Algorithms Illuminated*, part 3 (greedy scheduling by ratio, with the exchange argument): [algorithmsilluminated.org](https://www.algorithmsilluminated.org/).
