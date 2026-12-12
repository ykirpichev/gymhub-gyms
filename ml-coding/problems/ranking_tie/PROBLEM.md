# The result that changes with shard order

Two shards return documents with equal scores. The service concatenates whichever shard responds first, then uses a stable sort by score alone.

The product requires descending score and then ascending integer document ID. Which sort key makes the result independent of arrival order? Each row is `(score, doc_id)` and IDs are unique.
