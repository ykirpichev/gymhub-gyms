#### Idea
Merge overlapping intervals, the classic sweep: sort by start, extend the current run while the next interval starts
inside it, and close it otherwise. The sum of the merged runs is the busy time; the distances between consecutive runs
are the gaps.

#### Why overlaps must count once
A copy on one stream and a kernel on another can run at the same time. Adding their durations would report more than
100% busy. Nsight Systems' utilization row and `torch.profiler`'s GPU time both have this subtlety: the sum of kernel
times is not the time the GPU was busy when streams overlap.

#### Complexity
`O(n log n)` for the sort, `O(n)` for the sweep.

#### Pitfalls
- Taking the window's end from the last interval after sorting by start: a long interval earlier in the list can end
  later.
- Counting two back-to-back intervals (`end == start`) as a zero-length gap is fine, but they must not split busy
  time.
