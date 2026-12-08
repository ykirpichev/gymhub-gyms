#### The idea
An **exchange argument**: take any order and an adjacent pair `a, b` with `w_a / l_a < w_b / l_b`. Swapping them
lowers the total by `w_b·l_a − w_a·l_b > 0` and leaves every other job's completion time unchanged. An optimal order
therefore has no such pair, which means it is sorted by ratio, largest first. Two jobs with the same ratio swap at no
cost, so ties do not matter.

Two plausible rules fail: "largest weight first" ignores length, and "largest `weight − minutes` first" mixes units.
`[[3, 5], [1, 2]]` beats the second rule: `3 − 5 < 1 − 2`, yet the ratio order (job 0 first) costs `22` against `23`.

#### A solution
```python
def solve(jobs):
    order = sorted(jobs, key=lambda job: job[0] / job[1], reverse=True)
    total = clock = 0
    for weight, minutes in order:
        clock += minutes
        total += weight * clock
    return total
```

#### What it costs
`O(n log n)` for the sort. With weights and lengths at most 100 two different ratios differ by at least `1/10⁴`, so
floats order them correctly; with larger inputs compare cross products, as the C++ and Rust versions do.

#### Pitfalls
- Sorting by weight alone, or by `weight − minutes`.
- Comparing ratios with integer division: `3 / 5` and `1 / 2` are both `0` in C++.
- A 32-bit total in C++ or Rust.
