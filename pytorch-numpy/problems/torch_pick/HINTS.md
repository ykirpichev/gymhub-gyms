## Hint 1

Build a valid column index before gathering. Masking after an out-of-bounds read is too late.

## Hint 2

Use `log_softmax` directly. Remove only dimension 1.
