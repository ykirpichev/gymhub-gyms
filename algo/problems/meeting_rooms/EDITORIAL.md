#### The idea
The number of rooms needed is the peak number of meetings running at once. Sweep the events in time order with a
counter: `+1` at each start, `−1` at each end. Sorting starts and ends as two separate arrays and walking them with two
pointers does exactly that, and processing ends first on ties lets a room freed at `t` be reused at `t`.

<figure class="diagram"><svg viewBox="0 0 560 170" width="560" role="img" aria-label="Meetings on a timeline with the running count of rooms">
<line x1="20" y1="140" x2="540" y2="140" class="d-line"/>
<rect x="110" y="20" width="280" height="18" rx="3" class="d-a"/><text x="250" y="33" class="d-text" text-anchor="middle">[2, 9)</text>
<rect x="190" y="44" width="80" height="18" rx="3" class="d-b"/><text x="230" y="57" class="d-text" text-anchor="middle">[4, 6)</text>
<rect x="270" y="44" width="80" height="18" rx="3" class="d-b"/><text x="310" y="57" class="d-text" text-anchor="middle">[6, 8)</text>
<rect x="390" y="44" width="120" height="18" rx="3" class="d-b"/><text x="450" y="57" class="d-text" text-anchor="middle">[9, 12)</text>
<rect x="230" y="68" width="80" height="18" rx="3" class="d-c"/><text x="270" y="81" class="d-text" text-anchor="middle">[5, 7)</text>
<text x="20" y="100" class="d-muted" text-anchor="start">running count:</text>
<text x="150" y="120" class="d-text" text-anchor="middle">1</text><text x="210" y="120" class="d-text" text-anchor="middle">2</text><text x="250" y="120" class="d-text" text-anchor="middle">3</text><text x="290" y="120" class="d-text" text-anchor="middle">3</text><text x="330" y="120" class="d-text" text-anchor="middle">2</text><text x="370" y="120" class="d-text" text-anchor="middle">1</text><text x="450" y="120" class="d-text" text-anchor="middle">1</text>
<text x="20" y="162" class="d-muted" text-anchor="start">At 6 and at 9 one meeting ends as another starts: end first, so the count never reaches 4.</text>
</svg>
<figcaption>The answer is the peak of the running count over the sweep: 3, from time 5 to 7.</figcaption></figure>

#### A solution
```python
def solve(meetings):
    starts = sorted(s for s, _ in meetings)
    ends = sorted(e for _, e in meetings)
    rooms = best = j = 0
    for s in starts:
        while ends[j] <= s:        # every meeting that ended by s frees its room
            j += 1
            rooms -= 1
        rooms += 1
        best = max(best, rooms)
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Two sorted lists: starts and ends. Each start needs a room; every end at or before it frees one.
int solve(vector<vector<int>>& meetings) {
    vector<int> starts, ends;
    for (auto& m : meetings) {
        starts.push_back(m[0]);
        ends.push_back(m[1]);
    }
    sort(starts.begin(), starts.end());
    sort(ends.begin(), ends.end());
    int rooms = 0, best = 0;
    size_t j = 0;
    for (int s : starts) {
        while (ends[j] <= s) {  // a room freed at s can be reused at s
            ++j;
            --rooms;
        }
        best = max(best, ++rooms);
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Two sorted lists: starts and ends. Each start needs a room; every end at or before it frees one.
pub fn solve(meetings: Vec<(i64, i64)>) -> i64 {
    let mut starts: Vec<i64> = meetings.iter().map(|m| m.0).collect();
    let mut ends: Vec<i64> = meetings.iter().map(|m| m.1).collect();
    starts.sort_unstable();
    ends.sort_unstable();
    let (mut rooms, mut best, mut j) = (0i64, 0i64, 0usize);
    for &s in &starts {
        while ends[j] <= s {
            // a room freed at s can be reused at s
            j += 1;
            rooms -= 1;
        }
        rooms += 1;
        best = best.max(rooms);
    }
    best
}
```

</details>

`ends[j]` never runs past the end: there are as many ends as starts, and each start's own end is greater than it.

#### What it costs
`O(n log n)` for the two sorts, `O(n)` for the sweep. The heap version (sort by start, keep a min-heap of end times in
use) has the same complexity and also tells you **which** room each meeting gets, which is what you need to actually
assign rooms. The sweep-and-count pattern answers "maximum overlap" questions everywhere: concurrent sessions, peak
memory of a set of allocations, or how many GPUs a batch of jobs needs at once.

#### Pitfalls
- Processing starts before ends at equal times: back-to-back meetings get separate rooms.
- Answering with the number of overlapping **pairs**, or with the length of the longest chain.
- Sorting meetings by end and greedily counting non-overlapping ones (that is interval scheduling, a different
  question).
