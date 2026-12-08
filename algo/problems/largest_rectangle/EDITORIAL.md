#### The idea
Every candidate rectangle is limited by its lowest bar. For bar `i` of height `h`, the widest rectangle of height `h`
runs from just after the nearest lower bar on the left to just before the nearest lower bar on the right. A stack of
indices with increasing heights finds both boundaries at the moment a bar is popped:

```mermaid
flowchart LR
    A["bar i arrives"] --> B{"stack top taller or equal?"}
    B -- yes --> C["pop top: right edge is i, left edge is new top"]
    C --> D["area = height × (i − left − 1)"]
    D --> B
    B -- no --> E["push i"]
```

A sentinel bar of height 0 at the end flushes the stack, so every bar is popped once.

#### A solution
```python
def solve(heights):
    stack = []                       # indices; heights increase from bottom to top
    best = 0
    for i, h in enumerate(list(heights) + [0]):
        while stack and heights[stack[-1]] >= h:
            top = heights[stack.pop()]
            left = stack[-1] if stack else -1
            best = max(best, top * (i - left - 1))
        stack.append(i)
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// A stack of indices with increasing heights. When a lower bar arrives, each taller bar popped
// is the shortest of a rectangle that spans from the new stack top to just before the new bar.
long long solve(vector<int>& heights) {
    vector<int> stack;
    long long best = 0;
    int n = heights.size();
    for (int i = 0; i <= n; ++i) {
        int h = i < n ? heights[i] : 0;
        while (!stack.empty() && heights[stack.back()] >= h) {
            long long top = heights[stack.back()];
            stack.pop_back();
            int left = stack.empty() ? -1 : stack.back();
            best = max(best, top * (i - left - 1));
        }
        stack.push_back(i);
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// A stack of indices with increasing heights. When a lower bar arrives, each taller bar popped
// is the shortest of a rectangle that spans from the new stack top to just before the new bar.
pub fn solve(heights: Vec<i64>) -> i64 {
    let n = heights.len();
    let mut stack: Vec<usize> = Vec::with_capacity(n);
    let mut best = 0i64;
    for i in 0..=n {
        let h = if i < n { heights[i] } else { 0 };
        while let Some(&top) = stack.last() {
            if heights[top] < h {
                break;
            }
            stack.pop();
            let width = match stack.last() {
                Some(&left) => i - left - 1,
                None => i,
            };
            best = best.max(heights[top] * width as i64);
        }
        stack.push(i);
    }
    best
}
```

</details>

Popping on `>=` handles equal heights: the earlier equal bar is popped with a narrower width, and the last one of the
run gets the full width, which is the one that counts.

#### What it costs
`O(n)` time, since each index is pushed and popped once, and `O(n)` for the stack. Divide and conquer around the minimum
is `O(n log n)` on average and `O(n²)` on sorted input. The same stack solves "next greater element", stock spans,
trapping rain water, and the "maximal rectangle of 1s in a binary matrix" (run this on each row's column heights).

#### Pitfalls
- Forgetting the sentinel, so bars still on the stack at the end are never measured.
- Width `i − left` instead of `i − left − 1`.
- Using the popped index as the left boundary instead of the index **below** it on the stack.
- Mutating the input by appending the sentinel to `heights` itself.
