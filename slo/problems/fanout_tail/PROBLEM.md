# How often is the page slow?

A search page sends one request to each of 100 index shards and waits for all of them. Each shard, independently, is
slower than 1 s for 1% of requests.

What percentage of page loads wait more than 1 s for at least one shard?
