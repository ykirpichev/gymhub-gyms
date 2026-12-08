#### The idea
Draw the merges as a binary tree: the shards are leaves and each merge is an internal node. A shard's bytes are read
and written once for every merge above it, so

$$\text{cost} = \sum_{\text{shards}} \text{size} \times \text{depth}.$$

This is exactly the cost of a prefix code with the sizes as frequencies, and **Huffman's algorithm** minimizes it:
repeatedly merge the two smallest weights. The exchange argument: in an optimal tree, the two smallest shards can be
placed as siblings at the deepest level (swapping them with whatever is there does not raise the cost), so merging them
first is safe, and the merged file is then just another shard.

```mermaid
flowchart TD
    R["30"] --> A["12"]
    R --> B["18"]
    B --> C["8"]
    B --> D["10"]
    D --> E["4"]
    D --> F["6"]
```

The small shards 4 and 6 sit deepest and are paid for three times; 12 is paid for once.

#### A solution
```python
import heapq


def solve(sizes):
    heap = list(sizes)
    heapq.heapify(heap)
    cost = 0
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        cost += a + b
        heapq.heappush(heap, a + b)
    return cost
```

<details><summary>The same in C++</summary>

```cpp
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Huffman's greedy: always merge the two smallest files.
long long solve(vector<int>& sizes) {
    priority_queue<long long, vector<long long>, greater<long long>> heap(sizes.begin(), sizes.end());
    long long cost = 0;
    while (heap.size() > 1) {
        long long a = heap.top(); heap.pop();
        long long b = heap.top(); heap.pop();
        cost += a + b;
        heap.push(a + b);
    }
    return cost;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Huffman's greedy: always merge the two smallest files.
pub fn solve(sizes: Vec<i64>) -> i64 {
    let mut heap: BinaryHeap<Reverse<i64>> = sizes.into_iter().map(Reverse).collect();
    let mut cost = 0i64;
    while heap.len() > 1 {
        let Reverse(a) = heap.pop().unwrap();
        let Reverse(b) = heap.pop().unwrap();
        cost += a + b;
        heap.push(Reverse(a + b));
    }
    cost
}
```

</details>

#### What it costs
`O(n log n)`: `n − 1` merges, each a few heap operations. With the sizes already sorted, two queues (the original sizes
and the merged files, which come out in increasing order) give `O(n)`.

#### Pitfalls
- Merging in input order, or merging the largest first.
- Sorting once and merging neighbours: the merged file has to go back into the right position.
- Returning the size of the final file (the sum) instead of the total cost.

#### Follow-ups
- Merging three files at a time costs their sum: the `k`-ary Huffman algorithm, which first pads with zero-size files
  so that `(n − 1) % (k − 1) == 0`.
- Only **adjacent** files may be merged (the shards must stay in order): greedy fails; that is an interval DP in
  `O(n³)`, or the Garsia-Wachs algorithm in `O(n log n)`.
