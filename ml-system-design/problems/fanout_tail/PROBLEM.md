# Fan-out and the tail

A ranking request reads features from **100** shards in parallel and must wait for all of them. Each shard
independently answers slower than its own 99th-percentile latency **1%** of the time. What **percentage** of requests
wait for at least one slow shard? Give one decimal.
