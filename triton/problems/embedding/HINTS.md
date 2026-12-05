# Hints for embedding lookup

Each `## Hint` section is revealed one at a time by `gpu-gym hint embedding`.

## Hint 1

In Triton, give each program one token: load `row = tl.load(ids + i).to(tl.int32)`, then `tl.load(table + row * D + offs, mask=offs < D)` and store it to `out + i * D + offs`, with `BLOCK_SIZE = triton.next_power_of_2(D)`.

## Hint 2

`ids` holds whole numbers stored as floats. Convert before multiplying by `D`.

## Hint 3

For large `V * D`, compute the row offset in 64-bit: `.to(tl.int64)`.
