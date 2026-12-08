#### The idea
Merge sort counts inversions for free. When merging two sorted halves, every time an element from the **right** half
is taken before the remaining elements of the left half, it is smaller than all of them: that adds
`len(left) − i` inversions in one step.

```mermaid
flowchart TD
    A["[3, 1, 2, 5, 4]"] --> B["[3, 1]: 1 inversion"]
    A --> C["[2, 5, 4]: 1 inversion"]
    B --> D["merge [1, 3] with [2, 4, 5]"]
    C --> D
    D --> E["take 2 before 3: +1 crossing, total 3"]
```

The alternative is a Fenwick tree over value ranks: scan from the right, and for each value add how many smaller values
have been seen.

#### A solution
```python
def solve(nums):
    a = list(nums)
    buf = [0] * len(a)
    total = 0
    width = 1
    while width < len(a):                      # bottom-up merge sort: no recursion limit to worry about
        for lo in range(0, len(a), 2 * width):
            mid, hi = min(lo + width, len(a)), min(lo + 2 * width, len(a))
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if a[i] <= a[j]:               # <= keeps equal values from counting
                    buf[k] = a[i]; i += 1
                else:
                    buf[k] = a[j]; j += 1
                    total += mid - i           # a[j] is smaller than every remaining left element
                k += 1
            buf[k:k + mid - i] = a[i:mid]
            k += mid - i
            buf[k:k + hi - j] = a[j:hi]
            a[lo:hi] = buf[lo:hi]
        width *= 2
    return total
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Bottom-up merge sort that counts, for each element taken from the right half,
// how many left-half elements are still waiting (all of them are larger).
long long solve(vector<int>& nums) {
    int n = nums.size();
    vector<int> a(nums), buf(n);
    long long count = 0;
    for (int width = 1; width < n; width *= 2) {
        for (int lo = 0; lo < n; lo += 2 * width) {
            int mid = min(lo + width, n), hi = min(lo + 2 * width, n);
            int i = lo, j = mid, t = lo;
            while (i < mid && j < hi) {
                if (a[j] < a[i]) {
                    buf[t++] = a[j++];
                    count += mid - i;
                } else {
                    buf[t++] = a[i++];
                }
            }
            while (i < mid) buf[t++] = a[i++];
            while (j < hi) buf[t++] = a[j++];
        }
        swap(a, buf);
    }
    return count;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Bottom-up merge sort that counts, for each element taken from the right half,
// how many left-half elements are still waiting (all of them are larger).
pub fn solve(nums: Vec<i64>) -> i64 {
    let n = nums.len();
    let mut a = nums;
    let mut buf = vec![0i64; n];
    let mut count = 0i64;
    let mut width = 1;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + width).min(n);
            let hi = (lo + 2 * width).min(n);
            let (mut i, mut j, mut t) = (lo, mid, lo);
            while i < mid && j < hi {
                if a[j] < a[i] {
                    buf[t] = a[j];
                    j += 1;
                    count += (mid - i) as i64;
                } else {
                    buf[t] = a[i];
                    i += 1;
                }
                t += 1;
            }
            buf[t..t + mid - i].copy_from_slice(&a[i..mid]);
            t += mid - i;
            buf[t..t + hi - j].copy_from_slice(&a[j..hi]);
            lo += 2 * width;
        }
        std::mem::swap(&mut a, &mut buf);
        width *= 2;
    }
    count
}
```

</details>

#### What it costs
`O(n log n)` time and `O(n)` extra memory. In C++ the same merge sort runs in a few milliseconds for 200,000 values;
keep `total` in `long long`, since the count can reach `n(n−1)/2 ≈ 2·10¹⁰`. In Python, the Fenwick version
(`O(n log n)` after coordinate compression) is a similar speed; `sorted()`-based tricks with `bisect.insort` are
`O(n²)` in the worst case because of list insertion.

#### Pitfalls
- Taking from the right on ties (`<` instead of `<=`), which counts equal pairs as inversions.
- An `int` counter in C++.
- Recursive merge sort with list slicing in Python: correct, but the copies make it slow; bottom-up with one buffer is
  faster.
