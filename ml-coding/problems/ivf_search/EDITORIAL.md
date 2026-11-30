#### Approach

Two levels of exact search: first over the `nlist` centroids to choose cells, then over the items in those cells. The
cost is `nlist + nprobe · N / nlist` distance computations instead of `N`; with `nlist ≈ √N` both terms are about
`√N`.

The third and fourth tests show the failure mode: a query on the border of two cells whose true nearest neighbour sits
in the other cell. Raising `nprobe` fixes it at the cost of speed. In production you sweep `nprobe` and plot recall@k
against latency, and you pick the cheapest point that meets the recall target.

**Interview focus:** where IVF loses recall, and the `nprobe` trade-off.
