## Hint 1

Write `rms`, `split` and `merge` as small helpers; `split` is `z.reshape(T, H, d).transpose(1, 0, 2)`.

## Hint 2

Test pieces separately: with `wo` all zeros the attention branch disappears and `h == x`.
