# Find a counterexample for masked softmax

**Level:** medium   **Teaches:** what masked lanes do inside a reduction, and why "the tests pass" is not "it works"

The row softmax below passes all the listed tests. **Find an input that produces an incorrect result.** Leave the kernel unchanged.

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)          # BLOCK = triton.next_power_of_2(cols)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
    x = x - tl.max(x, axis=0)
    e = tl.where(mask, tl.exp(x), 0.0)  # padding kept out of the sum
    tl.store(y_ptr + row * cols + offs, e / tl.sum(e, axis=0), mask=mask)
```

The kernel runs with one program per row: `softmax_kernel[(rows,)](X, Y, cols, BLOCK=triton.next_power_of_2(cols))`.

## What you write

Instead of `solve`, your file defines `make_case()`, which returns one input as a dict:

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × cols` | input |
| `Y` | float32 tensor | `rows × cols` | output (any values; it is overwritten) |
| `rows` | int |  | size |
| `cols` | int |  | size |

**Submit** runs the supplied kernel and the reference (`torch.softmax` in float64) on your case. You pass when
their outputs differ. A crash does not count, and neither does an input the reference rejects: the bug has to give a
wrong answer on a valid input. **Run** shows both outputs side by side.

## Think first

The kernel excludes padding from the sum with `tl.where`, so the sum is right. The padding still takes part in
`tl.max`. Softmax does not change when you shift a row by a constant, so a wrong max is often harmless: look at the
test with every value negative, which passes. When is a wrong max *not* harmless?
