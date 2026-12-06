## Hint 1

Work in `np.uint64` to avoid overflow while adding, then go back to `np.uint32` and `.view(np.float32)`.

## Hint 2

`lsb = (bits >> 16) & 1`; `bits = (bits + 0x7FFF + lsb) & 0xFFFF0000`.
