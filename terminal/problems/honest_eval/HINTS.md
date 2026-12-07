## Hint 1

List every place the script decides what goes into the numerator and the denominator. Which items
does it skip, and does `EVAL.md` allow skipping them?

## Hint 2

"Only the first prediction counts" closes a quiet best-of-n: with retries, `any(...)` scores an item
correct if any attempt was right.

## Hint 3

Write one `normalize()` and use it for both the contamination check (prompts) and the comparison
(answers and outputs). Remember `0.0000` when nothing is scored.
