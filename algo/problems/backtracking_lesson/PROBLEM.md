# Lesson: recursion and backtracking

Some problems have no clever shortcut: you must search a space of choices. **Backtracking** does that search depth
first, building a solution one decision at a time and undoing the last decision when it leads nowhere. Its cost is the
size of the tree it explores, so the whole art is in exploring less of it.

## The template

```python
def backtrack(state):
    if complete(state):
        record(state)
        return
    for choice in choices(state):
        if not allowed(state, choice):      # prune: no completion can be valid
            continue
        apply(state, choice)
        backtrack(state)
        undo(state, choice)                 # restore the state for the next choice
```

Three habits prevent most bugs: record a **copy** of the state, always **undo** what you applied, and decide in advance
the order in which choices are made, so each solution is generated exactly once.

## Making the tree smaller

- **Prune early.** Check a constraint as soon as it becomes decidable, not at the leaves. A rule between the first two
  decisions then removes a whole subtree.
- **Order the choices.** Try the most constrained decision first (largest item, fewest remaining options). Failures are
  found near the root, where pruning saves the most.
- **Break symmetry.** If two choices lead to equivalent states (two empty devices, two equal items), try only one.
- **Memoize.** If the rest of the search depends only on part of the state (a position in a string, a set of used items
  as a bitmask), cache the result by that part. The search tree becomes a DAG, and it is now a dynamic program
  written top down.

| Search                        | States without memo | With memo        |
| ----------------------------- | ------------------- | ---------------- |
| split a string into pieces    | exponential paths   | `n + 1` positions |
| assign `n` items to `k` bins  | `k^n` assignments   | `2^n` used-sets   |

## Recursion in Python

Python's default recursion limit is about 1,000 frames. Backtracking depth is usually the number of decisions, which is
fine; deep recursion over long inputs is better written with an explicit stack.

## In ML systems

Enumerating valid hyperparameter grids with constraints, placing model shards on devices when the instance is small,
tokenizer debugging (every segmentation of a word), constraint solving in schedulers, and beam search, which is
backtracking that keeps only the best few branches.

## Exercises in this track

[Valid configurations for a hyperparameter sweep](#/gym/algo/sweep_configs),
[Split layers into equal shards](#/gym/algo/equal_shards) and
[Every way to split a word into tokens](#/gym/algo/token_splits).

## Further reading

- Jeff Erickson, *Algorithms*, chapter 2 (backtracking) and chapter 3 (dynamic programming as memoized recursion):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Donald Knuth, [Dancing Links](https://arxiv.org/abs/cs/0011047) (2000), an elegant data structure for undoing choices
  in exact-cover searches.
- Python's [`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache), the one-line
  memo.
