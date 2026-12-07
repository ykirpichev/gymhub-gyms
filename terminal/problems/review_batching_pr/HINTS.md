## Hint 1

The tests only use requests that are already sorted and counts that divide evenly. Try
`run_batched([[1, 2, 3], [4]], ...)` and five one-token requests with `max_batch_size=2`.

## Hint 2

The token budget is about the padded batch: `rows x width`, where `width` grows when a longer
request joins. Summing the unpadded lengths underestimates it.

## Hint 3

Collect outputs into a list indexed by the original position (`results[i] = ...`), and remember the
batch that is still open when the loop ends.
