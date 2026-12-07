# Fleet latency quantiles

Each replica exports a cumulative latency histogram: `le` is the list of bucket upper bounds in ms
(increasing, the last one `"+Inf"`), and `count[i]` is the number of requests that took **at most**
`le[i]` ms (so `count` never decreases, and `count[-1]` is the replica's total).

`fleet_quantile(histograms, q)` (`0 < q <= 1`) answers: what is the q-quantile of latency over all
requests served by the fleet?

1. All replicas must use the same `le` list; if they do not, raise `ValueError`. An empty list of
   histograms also raises `ValueError`.
2. The fleet histogram is the bucket-by-bucket sum of the replicas' cumulative counts.
3. With `n` requests in total, the q-quantile is the request of rank `r = ceil(q x n)` (1-based) when
   requests are sorted by latency. Answer the upper bound `le[i]` of the first bucket whose cumulative
   count is at least `r`, as a float; if that bucket is `"+Inf"`, answer `math.inf`.
4. With no requests at all (`n == 0`), answer `None`.

Compute `r` exactly: `q x n` in floating point can land a hair above an integer (`0.07 x 100` is
`7.000000000000001`).
