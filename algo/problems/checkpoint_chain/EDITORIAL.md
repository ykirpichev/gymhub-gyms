#### The idea
Two passes. A right-to-left patience-sorting pass computes, for every position, the longest chain that starts there. Then a left-to-right greedy pass picks, at each step, the earliest checkpoint that is below the previous loss and can still start a chain of the remaining length. A smaller index at any step makes the whole list lexicographically smaller, and the `longest` values guarantee that the greedy pick can always be completed.

#### A solution
```python
import bisect


def solve(losses):
    n = len(losses)
    longest, tails = [0] * n, []
    for i in range(n - 1, -1, -1):              # right to left: chains read backwards increase
        pos = bisect.bisect_left(tails, losses[i])
        if pos == len(tails):
            tails.append(losses[i])
        else:
            tails[pos] = losses[i]
        longest[i] = pos + 1
    need, bound, i, chain = len(tails), float("inf"), 0, []
    while need:
        while longest[i] < need or losses[i] >= bound:
            i += 1
        chain.append(i)
        bound, need, i = losses[i], need - 1, i + 1
    return chain
```

`bisect_left` makes the comparison strict: an equal loss replaces a tail instead of extending it, so equal losses never chain.

#### What it costs
`O(n log n)` for the first pass and `O(n)` for the second, with `O(n)` memory. This is the longest increasing subsequence, a classic since Schensted (1961). The "per-position length, then greedy reconstruction" pattern is the general way to turn a dynamic program's optimum value into a canonical optimal solution.

#### Pitfalls
- Reconstructing from the standard left-to-right pass's parent pointers: you get **a** longest chain, usually not the lexicographically smallest.
- `bisect_right` instead of `bisect_left`: equal losses then extend chains, which the spec forbids.
- Requiring `longest[i] == need` instead of `>= need` in the greedy pass: a checkpoint that starts an even longer chain can also start a shorter one.
