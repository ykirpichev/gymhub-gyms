# Hints for GPU busy time from a kernel trace

## Hint 1

Sort the kernels by start time. Now walk them in order and keep one "current busy span" `[cur_start, cur_end)`.

## Hint 2

For the next kernel `[start, end)`: if `start <= cur_end`, it extends the span (`cur_end = max(cur_end, end)`). Otherwise the span is finished: add its length to `busy`, record the gap `start - cur_end`, and start a new span.

## Hint 3

Don't forget the last span after the loop. Gaps are only measured between spans, so a single span gives `longest_gap = 0`.
