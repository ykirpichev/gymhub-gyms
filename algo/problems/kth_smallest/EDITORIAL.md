#### The idea
**Randomized selection.** Call a pivot good if it lands in the middle half of the current values; that happens with
probability 1/2, and then at least a quarter of the values are discarded. So the current size shrinks by a factor
3/4 every two partitions or so, in expectation, and the work `n + (3/4)n + (3/4)²n + …` sums to `O(n)`. The
median-of-medians pivot rule makes it worst-case `O(n)` at a larger constant.

```mermaid
flowchart LR
    A["values, k"] --> B["random pivot p"]
    B --> C{"k vs sizes of less / equal"}
    C -->|"k ≤ |less|"| D["recurse into less"]
    C -->|"within equal"| E["answer p"]
    C -->|"otherwise"| F["recurse into greater, k −= |less| + |equal|"]
```

#### A solution
```python
import random


def solve(values, k):
    rng = random.Random(12345)
    while True:
        pivot = values[rng.randrange(len(values))]
        less = [v for v in values if v < pivot]
        if k <= len(less):
            values = less
            continue
        equal = values.count(pivot)
        if k <= len(less) + equal:
            return pivot
        k -= len(less) + equal
        values = [v for v in values if v > pivot]
```

#### What it costs
Expected `O(n)` time. The Python version builds new lists, `O(n)` extra memory; the C++ and Rust versions partition in
place with the Dutch-flag scheme and use `O(1)` extra memory. `std::nth_element` and Rust's
`select_nth_unstable` are library versions of the same idea.

#### Pitfalls
- Sorting: correct, but `O(n log n)`.
- Always taking the first or last element as the pivot: quadratic on sorted input.
- A two-way partition: quadratic when all values are equal.
- Mixing up 1-based `k` and 0-based positions.
