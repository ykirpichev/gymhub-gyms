# batcher

`run_batched(requests, model_fn, max_batch_size, max_batch_tokens, pad_id=0)` runs a model over
tokenized requests in padded batches.

- `requests` is a list of non-empty lists of token ids. `model_fn(rows)` takes a batch of rows that
  all have the same width and returns one output list per row, each as long as its (padded) row.
- **Grouping.** Requests are taken in ascending order of length (ties keep their original order) and
  packed greedily: a request joins the current batch unless that would break a limit, in which case
  the current batch is closed and a new one starts with it.
- **Limits.** A batch has at most `max_batch_size` rows, and its padded size,
  `rows x width`, is at most `max_batch_tokens`. `width` is the length of the batch's longest request.
  A request longer than `max_batch_tokens` raises `ValueError` before the model is called at all.
- **Padding.** Rows are padded on the right with `pad_id`.
- **Results.** The result for a request is its model output with the padding positions removed, and
  results come back in the same order as `requests`. No requests: `[]`, and the model is not called.
