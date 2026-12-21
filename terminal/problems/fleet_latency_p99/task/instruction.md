# Fix the fleet p99

The inference dashboard's fleet latency numbers come from `/app/metrics/fleet.py`:

```
cd /app && python3 -m metrics data/replicas.json
```

The reported fleet p99 differs from the user-visible percentile and fluctuates when a small replica slows down. `/app/QUANTILES.md` defines what the numbers must mean.

Fix `metrics/fleet.py` so that `fleet_quantile(histograms, q)` follows `QUANTILES.md` exactly. Keep its
name and signature. Hidden tests call it on fresh fleets of replica histograms.
